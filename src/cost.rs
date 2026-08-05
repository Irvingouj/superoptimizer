//! Replaceable cost models (heuristic — not real hardware measurements).

use std::collections::BTreeMap;

use crate::analysis::depends_on;
use crate::ir::{Arena, ExprId, ExprKind, Function, ReductionKind};
use crate::symbols::{DimId, SymbolTable};

/// Concrete dimension bindings for reduction-aware costing.
pub type DimBindings = BTreeMap<String, u64>;

#[derive(Debug, Clone)]
pub struct CostBreakdown {
    pub total: f64,
    pub components: BTreeMap<String, f64>,
}

impl CostBreakdown {
    pub fn new() -> Self {
        Self {
            total: 0.0,
            components: BTreeMap::new(),
        }
    }

    pub fn add(&mut self, key: &str, amount: f64) {
        *self.components.entry(key.to_string()).or_insert(0.0) += amount;
        self.total += amount;
    }
}

impl Default for CostBreakdown {
    fn default() -> Self {
        Self::new()
    }
}

pub trait CostModel: Send + Sync {
    fn name(&self) -> &str;
    fn cost(
        &self,
        arena: &Arena,
        symbols: &SymbolTable,
        expr: ExprId,
        dims: &DimBindings,
    ) -> CostBreakdown;
}

/// Unit cost per AST node.
pub struct AstSize;

impl CostModel for AstSize {
    fn name(&self) -> &str {
        "ast-size"
    }
    fn cost(
        &self,
        arena: &Arena,
        _symbols: &SymbolTable,
        expr: ExprId,
        _dims: &DimBindings,
    ) -> CostBreakdown {
        let mut bd = CostBreakdown::new();
        let mut stack = vec![expr];
        let mut seen = std::collections::HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            bd.add("node", 1.0);
            push_children_cost(arena, id, &mut stack);
        }
        bd
    }
}

fn push_children_cost(arena: &Arena, id: ExprId, stack: &mut Vec<ExprId>) {
    match arena.get(id) {
        ExprKind::TensorLoad { indices, .. } => stack.extend(indices.iter().copied()),
        ExprKind::Add(xs) | ExprKind::Mul(xs) => stack.extend(xs.iter().copied()),
        ExprKind::Neg(e) => stack.push(*e),
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            stack.push(*numerator);
            stack.push(*denominator);
        }
        ExprKind::Pow { base, exponent } => {
            stack.push(*base);
            stack.push(*exponent);
        }
        ExprKind::Call { arguments, .. } => stack.extend(arguments.iter().copied()),
        ExprKind::Reduce {
            start, end, body, ..
        } => {
            stack.push(*start);
            stack.push(*end);
            stack.push(*body);
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            match arena.get_pred(*condition) {
                crate::ir::Predicate::Cmp { left, right, .. } => {
                    stack.push(*left);
                    stack.push(*right);
                }
            }
            stack.push(*then_expr);
            stack.push(*else_expr);
        }
        _ => {}
    }
}

/// Heuristic generic-CPU weights.
pub struct GenericCpu {
    pub add: f64,
    pub mul: f64,
    pub fma: f64,
    pub div: f64,
    pub sqrt: f64,
    pub rsqrt: f64,
    pub exp: f64,
    pub load: f64,
    pub reduction_iter: f64,
    pub select: f64,
}

impl Default for GenericCpu {
    fn default() -> Self {
        Self {
            add: 1.0,
            mul: 1.0,
            fma: 1.5,
            div: 8.0,
            sqrt: 12.0,
            rsqrt: 12.0,
            exp: 20.0,
            load: 3.0,
            reduction_iter: 1.0,
            select: 2.0,
        }
    }
}

impl CostModel for GenericCpu {
    fn name(&self) -> &str {
        "generic-cpu"
    }
    fn cost(
        &self,
        arena: &Arena,
        symbols: &SymbolTable,
        expr: ExprId,
        dims: &DimBindings,
    ) -> CostBreakdown {
        weighted_cost(
            arena,
            symbols,
            expr,
            dims,
            &Weights {
                add: self.add,
                mul: self.mul,
                fma: self.fma,
                div: self.div,
                sqrt: self.sqrt,
                rsqrt: self.rsqrt,
                exp: self.exp,
                load: self.load,
                reduction_iter: self.reduction_iter,
                select: self.select,
                invariant_penalty: 0.5,
            },
        )
    }
}

/// Heuristic generic-GPU weights (emphasize div, nonlinear, loads, reductions).
pub struct GenericGpu {
    pub add: f64,
    pub mul: f64,
    pub fma: f64,
    pub div: f64,
    pub sqrt: f64,
    pub rsqrt: f64,
    pub exp: f64,
    pub load: f64,
    pub reduction_iter: f64,
    pub select: f64,
    /// Extra cost multiplier for recomputing loop-invariants inside reductions.
    pub invariant_recompute: f64,
}

impl Default for GenericGpu {
    fn default() -> Self {
        Self {
            add: 1.0,
            mul: 1.0,
            fma: 1.0,
            div: 40.0,
            sqrt: 30.0,
            rsqrt: 20.0,
            exp: 50.0,
            load: 10.0,
            reduction_iter: 2.0,
            select: 3.0,
            invariant_recompute: 8.0,
        }
    }
}

impl CostModel for GenericGpu {
    fn name(&self) -> &str {
        "generic-gpu"
    }
    fn cost(
        &self,
        arena: &Arena,
        symbols: &SymbolTable,
        expr: ExprId,
        dims: &DimBindings,
    ) -> CostBreakdown {
        weighted_cost(
            arena,
            symbols,
            expr,
            dims,
            &Weights {
                add: self.add,
                mul: self.mul,
                fma: self.fma,
                div: self.div,
                sqrt: self.sqrt,
                rsqrt: self.rsqrt,
                exp: self.exp,
                load: self.load,
                reduction_iter: self.reduction_iter,
                select: self.select,
                invariant_penalty: self.invariant_recompute,
            },
        )
    }
}

struct Weights {
    add: f64,
    mul: f64,
    fma: f64,
    div: f64,
    sqrt: f64,
    rsqrt: f64,
    exp: f64,
    load: f64,
    reduction_iter: f64,
    select: f64,
    invariant_penalty: f64,
}

fn weighted_cost(
    arena: &Arena,
    symbols: &SymbolTable,
    expr: ExprId,
    dims: &DimBindings,
    w: &Weights,
) -> CostBreakdown {
    let mut bd = CostBreakdown::new();
    cost_rec(arena, symbols, expr, dims, w, 1.0, None, &mut bd);
    bd
}

fn cost_rec(
    arena: &Arena,
    symbols: &SymbolTable,
    id: ExprId,
    dims: &DimBindings,
    w: &Weights,
    mult: f64,
    reduction_binder: Option<crate::symbols::IndexId>,
    bd: &mut CostBreakdown,
) {
    match arena.get(id) {
        ExprKind::Constant(_)
        | ExprKind::ScalarSymbol(_)
        | ExprKind::DimRef(_)
        | ExprKind::IndexRef(_) => {
            bd.add("leaf", 0.1 * mult);
        }
        ExprKind::TensorLoad { indices, .. } => {
            bd.add("tensor_load", w.load * mult);
            for &i in indices {
                cost_rec(arena, symbols, i, dims, w, mult, reduction_binder, bd);
            }
        }
        ExprKind::Add(terms) => {
            // Detect FMA-like: mul + other
            let has_mul = terms
                .iter()
                .any(|&t| matches!(arena.get(t), ExprKind::Mul(_)));
            if has_mul && terms.len() == 2 {
                bd.add("fma_like", w.fma * mult);
            } else {
                bd.add("add", w.add * (terms.len().saturating_sub(1) as f64) * mult);
            }
            for &t in terms {
                cost_rec(arena, symbols, t, dims, w, mult, reduction_binder, bd);
            }
        }
        ExprKind::Mul(factors) => {
            bd.add(
                "mul",
                w.mul * (factors.len().saturating_sub(1) as f64) * mult,
            );
            for &f in factors {
                cost_rec(arena, symbols, f, dims, w, mult, reduction_binder, bd);
            }
        }
        ExprKind::Neg(e) => {
            bd.add("neg", w.add * mult);
            cost_rec(arena, symbols, *e, dims, w, mult, reduction_binder, bd);
        }
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            bd.add("div", w.div * mult);
            // Penalty if div is inside reduction and denom is invariant
            if let Some(b) = reduction_binder {
                if !depends_on(arena, *denominator, b) {
                    bd.add("invariant_div_in_loop", w.invariant_penalty * mult);
                }
            }
            cost_rec(
                arena,
                symbols,
                *numerator,
                dims,
                w,
                mult,
                reduction_binder,
                bd,
            );
            cost_rec(
                arena,
                symbols,
                *denominator,
                dims,
                w,
                mult,
                reduction_binder,
                bd,
            );
        }
        ExprKind::Pow { base, exponent } => {
            bd.add("pow", w.exp * mult);
            cost_rec(arena, symbols, *base, dims, w, mult, reduction_binder, bd);
            cost_rec(
                arena,
                symbols,
                *exponent,
                dims,
                w,
                mult,
                reduction_binder,
                bd,
            );
        }
        ExprKind::Call {
            function,
            arguments,
        } => {
            let c = match function {
                Function::Exp => w.exp,
                Function::Sqrt => w.sqrt,
                Function::Rsqrt => w.rsqrt,
                Function::Reciprocal => w.div * 0.8,
                Function::Abs => w.add,
                Function::Min | Function::Max => w.select,
            };
            bd.add(function.name(), c * mult);
            if let Some(b) = reduction_binder {
                if matches!(
                    function,
                    Function::Reciprocal | Function::Sqrt | Function::Rsqrt | Function::Exp
                ) && arguments.iter().all(|&a| !depends_on(arena, a, b))
                {
                    bd.add("invariant_nonlinear_in_loop", w.invariant_penalty * mult);
                }
            }
            for &a in arguments {
                cost_rec(arena, symbols, a, dims, w, mult, reduction_binder, bd);
            }
        }
        ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let iters = estimate_iters(arena, symbols, *start, *end, dims).max(1) as f64;
            let base = match kind {
                ReductionKind::Sum => w.reduction_iter,
                ReductionKind::Max => w.reduction_iter * 1.2,
            };
            bd.add("reduction_overhead", base * iters * mult);
            cost_rec(arena, symbols, *start, dims, w, mult, reduction_binder, bd);
            cost_rec(arena, symbols, *end, dims, w, mult, reduction_binder, bd);
            cost_rec(
                arena,
                symbols,
                *body,
                dims,
                w,
                mult * iters,
                Some(*binder),
                bd,
            );
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            bd.add("select", w.select * mult);
            match arena.get_pred(*condition) {
                crate::ir::Predicate::Cmp { left, right, .. } => {
                    cost_rec(arena, symbols, *left, dims, w, mult, reduction_binder, bd);
                    cost_rec(arena, symbols, *right, dims, w, mult, reduction_binder, bd);
                }
            }
            cost_rec(
                arena,
                symbols,
                *then_expr,
                dims,
                w,
                mult,
                reduction_binder,
                bd,
            );
            cost_rec(
                arena,
                symbols,
                *else_expr,
                dims,
                w,
                mult,
                reduction_binder,
                bd,
            );
        }
    }
}

fn estimate_iters(
    arena: &Arena,
    symbols: &SymbolTable,
    start: ExprId,
    end: ExprId,
    dims: &DimBindings,
) -> u64 {
    let s = eval_dim_expr(arena, symbols, start, dims).unwrap_or(0);
    let e = eval_dim_expr(arena, symbols, end, dims).unwrap_or(1);
    e.saturating_sub(s).max(1)
}

fn eval_dim_expr(
    arena: &Arena,
    symbols: &SymbolTable,
    id: ExprId,
    dims: &DimBindings,
) -> Option<u64> {
    match arena.get(id) {
        ExprKind::Constant(n) => Some(n.as_f64().max(0.0) as u64),
        ExprKind::DimRef(d) => {
            let name = symbols.dim_name(*d);
            dims.get(name).copied()
        }
        ExprKind::Neg(e) => eval_dim_expr(arena, symbols, *e, dims).map(|v| 0u64.saturating_sub(v)),
        ExprKind::Add(xs) => {
            let mut acc = 0u64;
            for &x in xs {
                acc = acc.saturating_add(eval_dim_expr(arena, symbols, x, dims)?);
            }
            Some(acc)
        }
        _ => None,
    }
}

pub fn parse_cost_model(name: &str) -> Option<Box<dyn CostModel>> {
    match name {
        "ast-size" => Some(Box::new(AstSize)),
        "generic-cpu" => Some(Box::new(GenericCpu::default())),
        "generic-gpu" => Some(Box::new(GenericGpu::default())),
        _ => None,
    }
}

/// Explain cost difference between original and candidate.
pub fn explain_cost_delta(before: &CostBreakdown, after: &CostBreakdown) -> Vec<String> {
    let mut lines = Vec::new();
    let mut keys: std::collections::BTreeSet<&str> =
        before.components.keys().map(|s| s.as_str()).collect();
    keys.extend(after.components.keys().map(|s| s.as_str()));
    for k in keys {
        let b = before.components.get(k).copied().unwrap_or(0.0);
        let a = after.components.get(k).copied().unwrap_or(0.0);
        let d = a - b;
        if d.abs() < 1e-9 {
            continue;
        }
        if d < 0.0 {
            lines.push(format!("- removed {:.0} {k} cost", -d));
        } else {
            lines.push(format!("+ added {:.0} {k} cost", d));
        }
    }
    // Special narrative for invariant hoisting
    let inv_before = before
        .components
        .get("invariant_div_in_loop")
        .copied()
        .unwrap_or(0.0)
        + before
            .components
            .get("invariant_nonlinear_in_loop")
            .copied()
            .unwrap_or(0.0);
    let inv_after = after
        .components
        .get("invariant_div_in_loop")
        .copied()
        .unwrap_or(0.0)
        + after
            .components
            .get("invariant_nonlinear_in_loop")
            .copied()
            .unwrap_or(0.0);
    if inv_after < inv_before - 1e-9 {
        lines.push("- hoisted one or more loop-invariant expressions".into());
    }
    lines
}

// silence unused DimId
#[allow(dead_code)]
fn _dim(d: DimId) -> DimId {
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::parse_and_lower;

    #[test]
    fn ast_size_positive() {
        let r = parse_and_lower(
            "dim N; index i in 0..N; tensor A[N]: f32; tensor O[N]: f32; O[i] = A[i] + 1;",
        );
        let prog = r.program.unwrap();
        let c = AstSize.cost(
            &prog.arena,
            &prog.symbols,
            prog.assignments[0].value,
            &BTreeMap::new(),
        );
        assert!(c.total >= 3.0);
    }

    #[test]
    fn gpu_penalizes_div_more_than_cpu() {
        let r = parse_and_lower(
            "dim N; index i in 0..N; tensor A[N]: f32; tensor O[N]: f32; O[i] = A[i] / 2;",
        );
        let prog = r.program.unwrap();
        let e = prog.assignments[0].value;
        let dims = BTreeMap::new();
        let cpu = GenericCpu::default().cost(&prog.arena, &prog.symbols, e, &dims);
        let gpu = GenericGpu::default().cost(&prog.arena, &prog.symbols, e, &dims);
        assert!(gpu.total > cpu.total);
    }
}
