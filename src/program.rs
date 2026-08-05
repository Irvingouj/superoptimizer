//! Program representation: declarations, assignments, and validation.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::diagnostics::{DiagnosticBag, SourceLocation};
use crate::ir::{Arena, CmpOp, ExprId, ExprKind, Function, Number, ReductionKind};
use crate::parser;
use crate::symbols::{IndexId, SymbolTable, TensorId};
use crate::syntax::{self, BinOp, Item, ReduceKind};
use crate::types::ScalarType;

/// LHS index: named index variable or integer constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssignIndex {
    Var(IndexId),
    Const(i64),
}

/// A tensor assignment: `Target[i, j] = expr`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Assignment {
    pub target: TensorId,
    pub indices: Vec<AssignIndex>,
    pub value: ExprId,
    pub location: SourceLocation,
}

/// Global index range declaration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalIndexRange {
    pub index: IndexId,
    pub start: ExprId,
    pub end: ExprId,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub symbols: SymbolTable,
    pub arena: Arena,
    pub global_indices: Vec<GlobalIndexRange>,
    pub assignments: Vec<Assignment>,
    /// Topological order of assignment indices, or empty if cyclic.
    pub dependency_order: Vec<usize>,
    /// For each assignment, the set of tensor ids it reads.
    pub reads: Vec<Vec<TensorId>>,
}

#[derive(Debug)]
pub struct ParseResult {
    pub program: Option<Program>,
    pub diagnostics: DiagnosticBag,
}

/// Parse and lower source into a validated program.
pub fn parse_and_lower(source: &str) -> ParseResult {
    let (file, mut diagnostics) = parser::parse(source);
    if diagnostics.has_errors() {
        return ParseResult {
            program: None,
            diagnostics,
        };
    }
    match lower(file, &mut diagnostics) {
        Some(program) => ParseResult {
            program: Some(program),
            diagnostics,
        },
        None => ParseResult {
            program: None,
            diagnostics,
        },
    }
}

fn lower(file: syntax::SourceFile, diagnostics: &mut DiagnosticBag) -> Option<Program> {
    let mut symbols = SymbolTable::new();
    let mut arena = Arena::new();
    let mut global_indices = Vec::new();
    let mut assignments = Vec::new();

    // Pass 1: dimensions
    for item in &file.items {
        if let Item::Dim(d) = item {
            if let Err(msg) = symbols.declare_dim(d.name.clone(), d.location) {
                diagnostics.error(msg, d.location);
            }
        }
    }

    // Pass 2: tensors
    for item in &file.items {
        if let Item::Tensor(t) = item {
            let mut shape = Vec::new();
            let mut shape_ok = true;
            for axis in &t.shape {
                match axis {
                    syntax::ShapeDim::Named(dim_name) => match symbols.lookup_dim(dim_name) {
                        Some(id) => shape.push(crate::symbols::Axis::Dim(id)),
                        None => {
                            diagnostics.error(format!("unknown dimension: {dim_name}"), t.location);
                            shape_ok = false;
                        }
                    },
                    syntax::ShapeDim::Const(n) => {
                        shape.push(crate::symbols::Axis::Const(*n));
                    }
                }
            }
            if !shape_ok {
                continue;
            }
            if let Err(msg) = symbols.declare_tensor(t.name.clone(), shape, t.dtype, t.location) {
                diagnostics.error(msg, t.location);
            }
        }
    }

    // Pass 3: global indices
    for item in &file.items {
        if let Item::Index(idx) = item {
            match symbols.declare_global_index(idx.name.clone(), idx.location) {
                Ok(id) => {
                    // Lower ranges with empty binder scope
                    let mut scope = Scope::new();
                    let start = lower_expr(
                        &idx.start,
                        &mut arena,
                        &mut symbols,
                        &mut scope,
                        diagnostics,
                    );
                    let end =
                        lower_expr(&idx.end, &mut arena, &mut symbols, &mut scope, diagnostics);
                    if let (Some(start), Some(end)) = (start, end) {
                        global_indices.push(GlobalIndexRange {
                            index: id,
                            start,
                            end,
                        });
                    }
                }
                Err(msg) => diagnostics.error(msg, idx.location),
            }
        }
    }

    // Pass 4: assignments
    // Track which tensors have been assigned (for conflict detection)
    let mut assigned: IndexMap<TensorId, SourceLocation> = IndexMap::new();

    for item in &file.items {
        if let Item::Assignment(a) = item {
            let target = match symbols.lookup_tensor(&a.target) {
                Some(id) => id,
                None => {
                    diagnostics.error(format!("unknown tensor: {}", a.target), a.location);
                    continue;
                }
            };
            if let Some(prev) = assigned.get(&target) {
                diagnostics.error(
                    format!(
                        "multiple conflicting assignments to tensor '{}'; previous at {}",
                        a.target, prev
                    ),
                    a.location,
                );
                continue;
            }

            let tensor_info = symbols.tensor_info(target);
            if a.indices.len() != tensor_info.shape.len() {
                diagnostics.error(
                    format!(
                        "assignment target rank mismatch: tensor '{}' has rank {}, got {} indices",
                        a.target,
                        tensor_info.shape.len(),
                        a.indices.len()
                    ),
                    a.location,
                );
                continue;
            }

            let mut index_ids = Vec::new();
            let mut scope = Scope::new();
            // Bind assignment indices from global declarations or accept constants
            let mut index_ok = true;
            for idx in &a.indices {
                match idx {
                    syntax::AssignIndex::Name(name) => match symbols.lookup_index(name) {
                        Some(id) => {
                            index_ids.push(AssignIndex::Var(id));
                            scope.bind(name.clone(), id);
                        }
                        None => {
                            diagnostics
                                .error(format!("use of undeclared index: {name}"), a.location);
                            index_ok = false;
                        }
                    },
                    syntax::AssignIndex::Const(v) => {
                        index_ids.push(AssignIndex::Const(*v));
                    }
                }
            }
            if !index_ok {
                continue;
            }

            let value = lower_expr(&a.value, &mut arena, &mut symbols, &mut scope, diagnostics);
            if let Some(value) = value {
                assigned.insert(target, a.location);
                assignments.push(Assignment {
                    target,
                    indices: index_ids,
                    value,
                    location: a.location,
                });
            }
        }
    }

    if diagnostics.has_errors() {
        return None;
    }

    // Compute reads and dependency order
    let mut reads = Vec::with_capacity(assignments.len());
    for a in &assignments {
        reads.push(collect_tensor_reads(&arena, a.value));
    }

    let dependency_order = match topo_sort(&assignments, &reads) {
        Ok(order) => order,
        Err(()) => {
            diagnostics.error(
                "cyclic assignment dependencies detected",
                assignments.first().map(|a| a.location).unwrap_or_default(),
            );
            return None;
        }
    };

    Some(Program {
        symbols,
        arena,
        global_indices,
        assignments,
        dependency_order,
        reads,
    })
}

/// Lexical scope mapping source names → IndexId (supports shadowing).
struct Scope {
    frames: Vec<Vec<(String, IndexId)>>,
}

impl Scope {
    fn new() -> Self {
        Self {
            frames: vec![Vec::new()],
        }
    }

    fn push(&mut self) {
        self.frames.push(Vec::new());
    }

    fn pop(&mut self) {
        self.frames.pop();
    }

    fn bind(&mut self, name: String, id: IndexId) {
        self.frames.last_mut().unwrap().push((name, id));
    }

    fn lookup(&self, name: &str) -> Option<IndexId> {
        for frame in self.frames.iter().rev() {
            for (n, id) in frame.iter().rev() {
                if n == name {
                    return Some(*id);
                }
            }
        }
        None
    }
}

fn lower_expr(
    expr: &syntax::Expr,
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    scope: &mut Scope,
    diagnostics: &mut DiagnosticBag,
) -> Option<ExprId> {
    match &expr.kind {
        syntax::ExprKind::Int(v) => Some(arena.const_int(*v)),
        syntax::ExprKind::Float(v) => Some(arena.const_float(*v)),
        syntax::ExprKind::Ident(name) => {
            // Priority: bound index > global index > dimension > free scalar symbol
            if let Some(id) = scope.lookup(name) {
                return Some(arena.index_ref(id));
            }
            if let Some(id) = symbols.lookup_index(name) {
                return Some(arena.index_ref(id));
            }
            if let Some(id) = symbols.lookup_dim(name) {
                return Some(arena.dim_ref(id));
            }
            // Free scalar symbol
            let sid = symbols.intern_symbol(name, expr.location);
            Some(arena.scalar_symbol(sid))
        }
        syntax::ExprKind::TensorLoad { name, indices } => {
            let tensor = match symbols.lookup_tensor(name) {
                Some(id) => id,
                None => {
                    diagnostics.error(format!("unknown tensor: {name}"), expr.location);
                    return None;
                }
            };
            let info = symbols.tensor_info(tensor);
            if indices.len() != info.shape.len() {
                diagnostics.error(
                    format!(
                        "wrong tensor index arity for '{name}': expected {}, got {}",
                        info.shape.len(),
                        indices.len()
                    ),
                    expr.location,
                );
                return None;
            }
            let mut idxs = Vec::with_capacity(indices.len());
            for idx in indices {
                idxs.push(lower_expr(idx, arena, symbols, scope, diagnostics)?);
            }
            Some(arena.tensor_load(tensor, idxs))
        }
        syntax::ExprKind::UnaryNeg(inner) => {
            let e = lower_expr(inner, arena, symbols, scope, diagnostics)?;
            Some(arena.neg(e))
        }
        syntax::ExprKind::BinOp { op, left, right } => {
            // Comparison ops become select conditions only when used in select;
            // as standalone expressions we wrap them — but they only appear in select.
            match op {
                BinOp::Add => {
                    let l = lower_expr(left, arena, symbols, scope, diagnostics)?;
                    let r = lower_expr(right, arena, symbols, scope, diagnostics)?;
                    Some(arena.add(vec![l, r]))
                }
                BinOp::Sub => {
                    let l = lower_expr(left, arena, symbols, scope, diagnostics)?;
                    let r = lower_expr(right, arena, symbols, scope, diagnostics)?;
                    let neg_r = arena.neg(r);
                    Some(arena.add(vec![l, neg_r]))
                }
                BinOp::Mul => {
                    let l = lower_expr(left, arena, symbols, scope, diagnostics)?;
                    let r = lower_expr(right, arena, symbols, scope, diagnostics)?;
                    Some(arena.mul(vec![l, r]))
                }
                BinOp::Div => {
                    let l = lower_expr(left, arena, symbols, scope, diagnostics)?;
                    let r = lower_expr(right, arena, symbols, scope, diagnostics)?;
                    Some(arena.div(l, r))
                }
                BinOp::Pow => {
                    let l = lower_expr(left, arena, symbols, scope, diagnostics)?;
                    let r = lower_expr(right, arena, symbols, scope, diagnostics)?;
                    Some(arena.pow(l, r))
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    // Comparisons as values: select(cmp, 1, 0)
                    let l = lower_expr(left, arena, symbols, scope, diagnostics)?;
                    let r = lower_expr(right, arena, symbols, scope, diagnostics)?;
                    let cmp_op = match op {
                        BinOp::Eq => CmpOp::Eq,
                        BinOp::Ne => CmpOp::Ne,
                        BinOp::Lt => CmpOp::Lt,
                        BinOp::Le => CmpOp::Le,
                        BinOp::Gt => CmpOp::Gt,
                        BinOp::Ge => CmpOp::Ge,
                        _ => unreachable!(),
                    };
                    let pred = arena.cmp(cmp_op, l, r);
                    let one = arena.one();
                    let zero = arena.zero();
                    Some(arena.select(pred, one, zero))
                }
            }
        }
        syntax::ExprKind::Call { name, args } => {
            let func = match Function::parse(name) {
                Some(f) => f,
                None => {
                    diagnostics.error(format!("unknown function: {name}"), expr.location);
                    return None;
                }
            };
            if args.len() != func.arity() {
                diagnostics.error(
                    format!(
                        "function '{name}' expects {} argument(s), got {}",
                        func.arity(),
                        args.len()
                    ),
                    expr.location,
                );
                return None;
            }
            let mut lowered = Vec::with_capacity(args.len());
            for a in args {
                lowered.push(lower_expr(a, arena, symbols, scope, diagnostics)?);
            }
            Some(arena.call(func, lowered))
        }
        syntax::ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let start_e = lower_expr(start, arena, symbols, scope, diagnostics)?;
            let end_e = lower_expr(end, arena, symbols, scope, diagnostics)?;
            // Fresh binder for this reduction (handles shadowing)
            let binder_id = symbols.fresh_binder(binder.clone(), expr.location);
            scope.push();
            scope.bind(binder.clone(), binder_id);
            let body_e = lower_expr(body, arena, symbols, scope, diagnostics);
            scope.pop();
            let body_e = body_e?;
            let rkind = match kind {
                ReduceKind::Sum => ReductionKind::Sum,
                ReduceKind::Max => ReductionKind::Max,
            };
            // Static check: start/end constants where detectable
            if let (ExprKind::Constant(s), ExprKind::Constant(e)) =
                (arena.get(start_e).clone(), arena.get(end_e).clone())
            {
                if s.as_f64() >= e.as_f64() {
                    diagnostics.warning(
                        format!("reduction range appears empty or inverted: {}..{}", s, e),
                        expr.location,
                    );
                }
            }
            Some(arena.reduce(rkind, binder_id, start_e, end_e, body_e))
        }
        syntax::ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            // Lower condition — if it's a comparison BinOp, make a predicate
            let pred = lower_condition(condition, arena, symbols, scope, diagnostics)?;
            let t = lower_expr(then_expr, arena, symbols, scope, diagnostics)?;
            let e = lower_expr(else_expr, arena, symbols, scope, diagnostics)?;
            Some(arena.select(pred, t, e))
        }
    }
}

fn lower_condition(
    expr: &syntax::Expr,
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    scope: &mut Scope,
    diagnostics: &mut DiagnosticBag,
) -> Option<crate::ir::PredicateId> {
    match &expr.kind {
        syntax::ExprKind::BinOp { op, left, right } => {
            let cmp_op = match op {
                BinOp::Eq => CmpOp::Eq,
                BinOp::Ne => CmpOp::Ne,
                BinOp::Lt => CmpOp::Lt,
                BinOp::Le => CmpOp::Le,
                BinOp::Gt => CmpOp::Gt,
                BinOp::Ge => CmpOp::Ge,
                _ => {
                    // Non-comparison: treat as != 0
                    let e = lower_expr(expr, arena, symbols, scope, diagnostics)?;
                    let zero = arena.zero();
                    return Some(arena.cmp(CmpOp::Ne, e, zero));
                }
            };
            let l = lower_expr(left, arena, symbols, scope, diagnostics)?;
            let r = lower_expr(right, arena, symbols, scope, diagnostics)?;
            Some(arena.cmp(cmp_op, l, r))
        }
        _ => {
            let e = lower_expr(expr, arena, symbols, scope, diagnostics)?;
            let zero = arena.zero();
            Some(arena.cmp(CmpOp::Ne, e, zero))
        }
    }
}

fn collect_tensor_reads(arena: &Arena, root: ExprId) -> Vec<TensorId> {
    let mut result = Vec::new();
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match arena.get(id) {
            ExprKind::TensorLoad { tensor, indices } => {
                if !result.contains(tensor) {
                    result.push(*tensor);
                }
                stack.extend(indices.iter().copied());
            }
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
            ExprKind::Constant(_)
            | ExprKind::ScalarSymbol(_)
            | ExprKind::DimRef(_)
            | ExprKind::IndexRef(_) => {}
        }
    }
    result
}

fn topo_sort(assignments: &[Assignment], reads: &[Vec<TensorId>]) -> Result<Vec<usize>, ()> {
    let n = assignments.len();
    let mut target_of: IndexMap<TensorId, usize> = IndexMap::new();
    for (i, a) in assignments.iter().enumerate() {
        target_of.insert(a.target, i);
    }

    let mut indegree = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![vec![]; n];
    for (i, rds) in reads.iter().enumerate() {
        for &t in rds {
            if let Some(&j) = target_of.get(&t) {
                if j != i {
                    adj[j].push(i);
                    indegree[i] += 1;
                }
            }
        }
    }

    let mut queue: Vec<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    // Deterministic: sort by assignment order for equal indegree
    queue.sort_unstable();
    let mut order = Vec::with_capacity(n);
    let mut qi = 0;
    while qi < queue.len() {
        let u = queue[qi];
        qi += 1;
        order.push(u);
        let mut next: Vec<usize> = Vec::new();
        for &v in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                next.push(v);
            }
        }
        next.sort_unstable();
        queue.extend(next);
    }
    if order.len() != n { Err(()) } else { Ok(order) }
}

impl Program {
    pub fn find_assignment(&self, name: &str) -> Option<&Assignment> {
        let tid = self.symbols.lookup_tensor(name)?;
        self.assignments.iter().find(|a| a.target == tid)
    }

    pub fn assignment_target_name(&self, a: &Assignment) -> &str {
        self.symbols.tensor_name(a.target)
    }

    pub fn dtype_of(&self, tensor: TensorId) -> ScalarType {
        self.symbols.tensor_info(tensor).dtype
    }
}

// Silence unused import warning for Number if not used in this file yet
#[allow(dead_code)]
fn _use_number() -> Number {
    Number::Int(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_dim() {
        let r = parse_and_lower("dim N; dim N;");
        assert!(r.diagnostics.has_errors());
    }

    #[test]
    fn unknown_tensor() {
        let r = parse_and_lower("dim N; index i in 0..N; Y[i] = 1;");
        assert!(r.diagnostics.has_errors());
    }

    #[test]
    fn rank_mismatch() {
        let r = parse_and_lower(
            "dim N; index i in 0..N; tensor X[N]: f32; tensor Y[N]: f32; Y[i] = X[i, i];",
        );
        assert!(r.diagnostics.has_errors());
    }

    #[test]
    fn assignment_rank_mismatch() {
        let r = parse_and_lower(
            "dim N; index i in 0..N; tensor X[N]: f32; tensor Y[N, N]: f32; Y[i] = X[i];",
        );
        assert!(r.diagnostics.has_errors());
    }

    #[test]
    fn shadowing_nested_reduce() {
        let src = r#"
            dim N; dim M;
            index i in 0..N;
            tensor X[N]: f32;
            tensor Y[M]: f32;
            tensor O[1]: f32;
            O[0] = sum(i in 0..N, sum(i in 0..M, X[i]));
        "#;
        // Note: inner X[i] refers to inner binder; X is rank 1 with dim N, but
        // inner binder ranges over M — rank is fine, semantically odd but valid
        // for shadowing test. Actually X[i] with i bound to M-range is ok.
        let r = parse_and_lower(src);
        // X has shape [N], loading with index is fine
        assert!(!r.diagnostics.has_errors(), "{:?}", r.diagnostics.all());
        let prog = r.program.unwrap();
        // Find nested reduces with different binder ids
        let root = prog.assignments[0].value;
        match prog.arena.get(root) {
            ExprKind::Reduce {
                binder: outer,
                body,
                ..
            } => match prog.arena.get(*body) {
                ExprKind::Reduce { binder: inner, .. } => {
                    assert_ne!(outer, inner);
                }
                other => panic!("expected inner reduce: {other:?}"),
            },
            other => panic!("expected outer reduce: {other:?}"),
        }
    }

    #[test]
    fn dependency_order() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f32;
            tensor B[N]: f32;
            tensor C[N]: f32;
            C[i] = B[i] + 1;
            B[i] = A[i] * 2;
        "#;
        let r = parse_and_lower(src);
        assert!(!r.diagnostics.has_errors(), "{:?}", r.diagnostics.all());
        let prog = r.program.unwrap();
        // B before C
        let order = &prog.dependency_order;
        let b_pos = order
            .iter()
            .position(|&i| prog.symbols.tensor_name(prog.assignments[i].target) == "B")
            .unwrap();
        let c_pos = order
            .iter()
            .position(|&i| prog.symbols.tensor_name(prog.assignments[i].target) == "C")
            .unwrap();
        assert!(b_pos < c_pos);
    }
}
