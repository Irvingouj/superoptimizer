//! Slow but correct dense row-major interpreter for the IR.

use std::collections::BTreeMap;

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use thiserror::Error;

use crate::ir::{Arena, ExprId, ExprKind, Function, Number, Predicate, ReductionKind};
use crate::program::{AssignIndex, Program};
use crate::symbols::{DimId, IndexId, SymbolId, TensorId};
use crate::types::ScalarType;

#[derive(Debug, Error)]
pub enum EvalError {
    #[error("missing dimension binding: {0}")]
    MissingDim(String),
    #[error("evaluation error: {0}")]
    Message(String),
    #[error("index out of bounds")]
    Oob,
}

pub type DimBindings = BTreeMap<String, u64>;

#[derive(Debug, Clone)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub dtype: ScalarType,
    pub data_f64: Vec<f64>,
}

impl TensorData {
    pub fn zeros(shape: Vec<usize>, dtype: ScalarType) -> Self {
        let n: usize = shape.iter().product();
        Self {
            shape,
            dtype,
            data_f64: vec![0.0; n],
        }
    }

    pub fn offset(&self, indices: &[usize]) -> Result<usize, EvalError> {
        if indices.len() != self.shape.len() {
            return Err(EvalError::Message("index rank mismatch".into()));
        }
        let mut off = 0usize;
        for (i, &idx) in indices.iter().enumerate() {
            if idx >= self.shape[i] {
                return Err(EvalError::Oob);
            }
            off = off * self.shape[i] + idx;
        }
        Ok(off)
    }

    pub fn get(&self, indices: &[usize]) -> Result<f64, EvalError> {
        let o = self.offset(indices)?;
        Ok(self.data_f64[o])
    }

    pub fn set(&mut self, indices: &[usize], v: f64) -> Result<(), EvalError> {
        let o = self.offset(indices)?;
        self.data_f64[o] = match self.dtype {
            ScalarType::F32 => v as f32 as f64,
            ScalarType::F64 => v,
        };
        Ok(())
    }
}

pub struct EvalContext<'a> {
    pub program: &'a Program,
    pub dim_values: BTreeMap<DimId, u64>,
    pub tensors: BTreeMap<TensorId, TensorData>,
    pub scalars: BTreeMap<SymbolId, f64>,
    /// Runtime binding of index variables.
    pub indices: BTreeMap<IndexId, i64>,
}

impl<'a> EvalContext<'a> {
    pub fn new(program: &'a Program, dims: &DimBindings) -> Result<Self, EvalError> {
        let mut dim_values = BTreeMap::new();
        for d in program.symbols.dims() {
            let v = dims
                .get(&d.name)
                .copied()
                .ok_or_else(|| EvalError::MissingDim(d.name.clone()))?;
            dim_values.insert(d.id, v);
        }
        let mut tensors = BTreeMap::new();
        for t in program.symbols.tensors() {
            let shape: Vec<usize> = t
                .shape
                .iter()
                .map(|axis| match axis {
                    crate::symbols::Axis::Dim(d) => *dim_values.get(d).unwrap() as usize,
                    crate::symbols::Axis::Const(n) => *n as usize,
                })
                .collect();
            tensors.insert(t.id, TensorData::zeros(shape, t.dtype));
        }
        Ok(Self {
            program,
            dim_values,
            tensors,
            scalars: BTreeMap::new(),
            indices: BTreeMap::new(),
        })
    }

    /// Fill input tensors (those never assigned) with deterministic random finite values.
    pub fn fill_inputs(&mut self, seed: u64) -> Result<(), EvalError> {
        let assigned: std::collections::HashSet<TensorId> =
            self.program.assignments.iter().map(|a| a.target).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for t in self.program.symbols.tensors() {
            if assigned.contains(&t.id) {
                continue;
            }
            let data = self.tensors.get_mut(&t.id).unwrap();
            for v in &mut data.data_f64 {
                // Avoid zeros and negatives for safer div/sqrt domains:
                // use values in [0.5, 1.5]
                *v = 0.5 + rng.r#gen::<f64>();
                if t.dtype == ScalarType::F32 {
                    *v = *v as f32 as f64;
                }
            }
        }
        // Free scalar symbols: positive values
        for s in self.program.symbols.symbols() {
            let v = 0.5 + rng.r#gen::<f64>();
            self.scalars.insert(s.id, v);
        }
        Ok(())
    }

    /// Evaluate all assignments in dependency order.
    pub fn eval_program(&mut self) -> Result<(), EvalError> {
        let order = self.program.dependency_order.clone();
        for &ai in &order {
            self.eval_assignment(ai)?;
        }
        Ok(())
    }

    fn eval_assignment(&mut self, ai: usize) -> Result<(), EvalError> {
        let assign = &self.program.assignments[ai];
        let target = assign.target;
        let value_expr = assign.value;
        let index_spec = assign.indices.clone();
        let shape = self.tensors.get(&target).unwrap().shape.clone();

        // Fixed const positions on LHS (e.g. Output[0]) constrain which points are written.
        let mut counters = vec![0usize; shape.len()];
        for (k, idx) in index_spec.iter().enumerate() {
            if let AssignIndex::Const(c) = idx {
                if *c < 0 || (*c as usize) >= shape[k] {
                    return Err(EvalError::Oob);
                }
                counters[k] = *c as usize;
            }
        }

        if shape.is_empty() {
            let v = self.eval_expr(value_expr)?;
            self.tensors.get_mut(&target).unwrap().data_f64[0] = v;
            return Ok(());
        }

        // Variable dimensions to iterate
        let var_dims: Vec<usize> = index_spec
            .iter()
            .enumerate()
            .filter_map(|(k, idx)| match idx {
                AssignIndex::Var(_) => Some(k),
                AssignIndex::Const(_) => None,
            })
            .collect();

        loop {
            for (k, idx) in index_spec.iter().enumerate() {
                if let AssignIndex::Var(id) = idx {
                    self.indices.insert(*id, counters[k] as i64);
                }
            }
            let v = self.eval_expr(value_expr)?;
            self.tensors.get_mut(&target).unwrap().set(&counters, v)?;

            // Increment only variable dimensions
            if var_dims.is_empty() {
                break;
            }
            let mut carry = true;
            for &d in var_dims.iter().rev() {
                if !carry {
                    break;
                }
                counters[d] += 1;
                if counters[d] < shape[d] {
                    carry = false;
                } else {
                    // reset variable dim; keep const dims fixed
                    if let AssignIndex::Const(c) = index_spec[d] {
                        counters[d] = c as usize;
                    } else {
                        counters[d] = 0;
                    }
                }
            }
            if carry {
                break;
            }
        }
        Ok(())
    }

    pub fn eval_expr(&mut self, id: ExprId) -> Result<f64, EvalError> {
        let arena = &self.program.arena;
        match arena.get(id) {
            ExprKind::Constant(n) => Ok(n.as_f64()),
            ExprKind::ScalarSymbol(s) => self
                .scalars
                .get(s)
                .copied()
                .ok_or_else(|| EvalError::Message(format!("unbound scalar {}", s.0))),
            ExprKind::DimRef(d) => Ok(*self.dim_values.get(d).unwrap() as f64),
            ExprKind::IndexRef(i) => self
                .indices
                .get(i)
                .map(|v| *v as f64)
                .ok_or_else(|| EvalError::Message(format!("unbound index {}", i.0))),
            ExprKind::TensorLoad { tensor, indices } => {
                let mut idxs = Vec::with_capacity(indices.len());
                for &ie in indices {
                    let v = self.eval_expr(ie)?;
                    idxs.push(v as i64 as usize);
                }
                self.tensors.get(tensor).unwrap().get(&idxs)
            }
            ExprKind::Add(terms) => {
                let mut acc = 0.0;
                for &t in terms {
                    acc += self.eval_expr(t)?;
                }
                Ok(acc)
            }
            ExprKind::Mul(factors) => {
                let mut acc = 1.0;
                for &f in factors {
                    acc *= self.eval_expr(f)?;
                }
                Ok(acc)
            }
            ExprKind::Neg(e) => Ok(-self.eval_expr(*e)?),
            ExprKind::Div {
                numerator,
                denominator,
            } => {
                let n = self.eval_expr(*numerator)?;
                let d = self.eval_expr(*denominator)?;
                if d == 0.0 {
                    return Err(EvalError::Message("division by zero".into()));
                }
                Ok(n / d)
            }
            ExprKind::Pow { base, exponent } => {
                let b = self.eval_expr(*base)?;
                let e = self.eval_expr(*exponent)?;
                Ok(b.powf(e))
            }
            ExprKind::Call {
                function,
                arguments,
            } => {
                let args: Result<Vec<_>, _> =
                    arguments.iter().map(|&a| self.eval_expr(a)).collect();
                let args = args?;
                Ok(match function {
                    Function::Exp => args[0].exp(),
                    Function::Sqrt => {
                        if args[0] < 0.0 {
                            return Err(EvalError::Message("sqrt of negative".into()));
                        }
                        args[0].sqrt()
                    }
                    Function::Rsqrt => {
                        if args[0] <= 0.0 {
                            return Err(EvalError::Message("rsqrt domain".into()));
                        }
                        1.0 / args[0].sqrt()
                    }
                    Function::Reciprocal => {
                        if args[0] == 0.0 {
                            return Err(EvalError::Message("reciprocal of zero".into()));
                        }
                        1.0 / args[0]
                    }
                    Function::Abs => args[0].abs(),
                    Function::Min => args[0].min(args[1]),
                    Function::Max => args[0].max(args[1]),
                })
            }
            ExprKind::Reduce {
                kind,
                binder,
                start,
                end,
                body,
            } => {
                let s = self.eval_expr(*start)? as i64;
                let e = self.eval_expr(*end)? as i64;
                let binder = *binder;
                let body = *body;
                let kind = *kind;
                match kind {
                    ReductionKind::Sum => {
                        let mut acc = 0.0;
                        for i in s..e {
                            self.indices.insert(binder, i);
                            acc += self.eval_expr(body)?;
                        }
                        Ok(acc)
                    }
                    ReductionKind::Max => {
                        if s >= e {
                            return Err(EvalError::Message("max over empty range".into()));
                        }
                        let mut acc = f64::NEG_INFINITY;
                        for i in s..e {
                            self.indices.insert(binder, i);
                            acc = acc.max(self.eval_expr(body)?);
                        }
                        Ok(acc)
                    }
                }
            }
            ExprKind::Select {
                condition,
                then_expr,
                else_expr,
            } => {
                let cond = match arena.get_pred(*condition) {
                    Predicate::Cmp { op, left, right } => {
                        let l = self.eval_expr(*left)?;
                        let r = self.eval_expr(*right)?;
                        match op {
                            crate::ir::CmpOp::Eq => (l - r).abs() < 1e-12,
                            crate::ir::CmpOp::Ne => (l - r).abs() >= 1e-12,
                            crate::ir::CmpOp::Lt => l < r,
                            crate::ir::CmpOp::Le => l <= r,
                            crate::ir::CmpOp::Gt => l > r,
                            crate::ir::CmpOp::Ge => l >= r,
                        }
                    }
                };
                if cond {
                    self.eval_expr(*then_expr)
                } else {
                    self.eval_expr(*else_expr)
                }
            }
        }
    }

    /// Evaluate a standalone expression with current bindings (for optimized candidates).
    pub fn eval_standalone(
        &mut self,
        arena: &Arena,
        expr: ExprId,
        free_index_bindings: &[(IndexId, i64)],
    ) -> Result<f64, EvalError> {
        for &(id, v) in free_index_bindings {
            self.indices.insert(id, v);
        }
        // Temporarily need to eval with different arena — copy approach:
        // We evaluate using a helper that takes arena separately.
        eval_with_arena(self, arena, expr)
    }
}

fn eval_with_arena(ctx: &mut EvalContext<'_>, arena: &Arena, id: ExprId) -> Result<f64, EvalError> {
    match arena.get(id) {
        ExprKind::Constant(n) => Ok(n.as_f64()),
        ExprKind::ScalarSymbol(s) => ctx
            .scalars
            .get(s)
            .copied()
            .ok_or_else(|| EvalError::Message(format!("unbound scalar {}", s.0))),
        ExprKind::DimRef(d) => Ok(*ctx.dim_values.get(d).unwrap_or(&0) as f64),
        ExprKind::IndexRef(i) => ctx
            .indices
            .get(i)
            .map(|v| *v as f64)
            .ok_or_else(|| EvalError::Message(format!("unbound index {}", i.0))),
        ExprKind::TensorLoad { tensor, indices } => {
            let mut idxs = Vec::with_capacity(indices.len());
            for &ie in indices {
                let v = eval_with_arena(ctx, arena, ie)?;
                idxs.push(v as i64 as usize);
            }
            ctx.tensors.get(tensor).unwrap().get(&idxs)
        }
        ExprKind::Add(terms) => {
            let mut acc = 0.0;
            for &t in terms {
                acc += eval_with_arena(ctx, arena, t)?;
            }
            Ok(acc)
        }
        ExprKind::Mul(factors) => {
            let mut acc = 1.0;
            for &f in factors {
                acc *= eval_with_arena(ctx, arena, f)?;
            }
            Ok(acc)
        }
        ExprKind::Neg(e) => Ok(-eval_with_arena(ctx, arena, *e)?),
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            let n = eval_with_arena(ctx, arena, *numerator)?;
            let d = eval_with_arena(ctx, arena, *denominator)?;
            if d == 0.0 {
                return Err(EvalError::Message("division by zero".into()));
            }
            Ok(n / d)
        }
        ExprKind::Pow { base, exponent } => {
            let b = eval_with_arena(ctx, arena, *base)?;
            let e = eval_with_arena(ctx, arena, *exponent)?;
            Ok(b.powf(e))
        }
        ExprKind::Call {
            function,
            arguments,
        } => {
            let args: Result<Vec<_>, _> = arguments
                .iter()
                .map(|&a| eval_with_arena(ctx, arena, a))
                .collect();
            let args = args?;
            Ok(match function {
                Function::Exp => args[0].exp(),
                Function::Sqrt => args[0].sqrt(),
                Function::Rsqrt => 1.0 / args[0].sqrt(),
                Function::Reciprocal => 1.0 / args[0],
                Function::Abs => args[0].abs(),
                Function::Min => args[0].min(args[1]),
                Function::Max => args[0].max(args[1]),
            })
        }
        ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let s = eval_with_arena(ctx, arena, *start)? as i64;
            let e = eval_with_arena(ctx, arena, *end)? as i64;
            let binder = *binder;
            let body = *body;
            match kind {
                ReductionKind::Sum => {
                    let mut acc = 0.0;
                    for i in s..e {
                        ctx.indices.insert(binder, i);
                        acc += eval_with_arena(ctx, arena, body)?;
                    }
                    Ok(acc)
                }
                ReductionKind::Max => {
                    let mut acc = f64::NEG_INFINITY;
                    for i in s..e {
                        ctx.indices.insert(binder, i);
                        acc = acc.max(eval_with_arena(ctx, arena, body)?);
                    }
                    Ok(acc)
                }
            }
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            let cond = match arena.get_pred(*condition) {
                Predicate::Cmp { op, left, right } => {
                    let l = eval_with_arena(ctx, arena, *left)?;
                    let r = eval_with_arena(ctx, arena, *right)?;
                    match op {
                        crate::ir::CmpOp::Eq => (l - r).abs() < 1e-12,
                        crate::ir::CmpOp::Ne => (l - r).abs() >= 1e-12,
                        crate::ir::CmpOp::Lt => l < r,
                        crate::ir::CmpOp::Le => l <= r,
                        crate::ir::CmpOp::Gt => l > r,
                        crate::ir::CmpOp::Ge => l >= r,
                    }
                }
            };
            if cond {
                eval_with_arena(ctx, arena, *then_expr)
            } else {
                eval_with_arena(ctx, arena, *else_expr)
            }
        }
    }
}

/// Evaluate expression over all free index combinations from assignment shape.
pub fn eval_assignment_expr(
    ctx: &mut EvalContext<'_>,
    arena: &Arena,
    indices: &[AssignIndex],
    shape: &[usize],
    expr: ExprId,
) -> Result<Vec<f64>, EvalError> {
    let mut out = Vec::new();
    if shape.is_empty() {
        out.push(eval_with_arena(ctx, arena, expr)?);
        return Ok(out);
    }
    let mut counters = vec![0usize; shape.len()];
    for (k, idx) in indices.iter().enumerate() {
        if let AssignIndex::Const(c) = idx {
            counters[k] = *c as usize;
        }
    }
    let var_dims: Vec<usize> = indices
        .iter()
        .enumerate()
        .filter_map(|(k, idx)| match idx {
            AssignIndex::Var(_) => Some(k),
            AssignIndex::Const(_) => None,
        })
        .collect();
    loop {
        for (k, idx) in indices.iter().enumerate() {
            if let AssignIndex::Var(id) = idx {
                ctx.indices.insert(*id, counters[k] as i64);
            }
        }
        out.push(eval_with_arena(ctx, arena, expr)?);
        if var_dims.is_empty() {
            break;
        }
        let mut carry = true;
        for &d in var_dims.iter().rev() {
            if !carry {
                break;
            }
            counters[d] += 1;
            if counters[d] < shape[d] {
                carry = false;
            } else {
                counters[d] = 0;
            }
        }
        if carry {
            break;
        }
    }
    Ok(out)
}

// silence unused Number
#[allow(dead_code)]
fn _n() -> Number {
    Number::Int(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::parse_and_lower;

    #[test]
    fn eval_simple() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f32;
            tensor O[N]: f32;
            O[i] = A[i] * 2 + 1;
        "#;
        let r = parse_and_lower(src);
        let prog = r.program.unwrap();
        let mut dims = DimBindings::new();
        dims.insert("N".into(), 4);
        let mut ctx = EvalContext::new(&prog, &dims).unwrap();
        // Set A = [1,2,3,4]
        for i in 0..4 {
            ctx.tensors
                .get_mut(&prog.symbols.lookup_tensor("A").unwrap())
                .unwrap()
                .data_f64[i] = (i + 1) as f64;
        }
        ctx.eval_program().unwrap();
        let o = &ctx.tensors[&prog.symbols.lookup_tensor("O").unwrap()].data_f64;
        assert_eq!(o[0], 3.0);
        assert_eq!(o[1], 5.0);
        assert_eq!(o[3], 9.0);
    }

    #[test]
    fn eval_reduction() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f64;
            tensor O[1]: f64;
            O[0] = sum(i in 0..N, A[i]);
        "#;
        let r = parse_and_lower(src);
        let prog = r.program.unwrap();
        let mut dims = DimBindings::new();
        dims.insert("N".into(), 5);
        let mut ctx = EvalContext::new(&prog, &dims).unwrap();
        for i in 0..5 {
            ctx.tensors
                .get_mut(&prog.symbols.lookup_tensor("A").unwrap())
                .unwrap()
                .data_f64[i] = 1.0;
        }
        ctx.eval_program().unwrap();
        let o = ctx.tensors[&prog.symbols.lookup_tensor("O").unwrap()].data_f64[0];
        assert!((o - 5.0).abs() < 1e-9);
    }
}
