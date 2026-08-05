//! Deterministic expression canonicalization.

use crate::analysis::alpha_normalize;
use crate::ir::{Arena, ExprId, ExprKind, Function, Number, Predicate, ReductionKind};
use crate::rewrite::SemanticMode;
use crate::symbols::SymbolTable;

/// Canonicalize `root` under the given semantic mode.
pub fn canonicalize(
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    root: ExprId,
    mode: SemanticMode,
) -> ExprId {
    let e = canon_rec(arena, root, mode);
    // Alpha-normalize bound names for stable printing/hashing
    alpha_normalize(arena, symbols, e)
}

fn canon_rec(arena: &mut Arena, id: ExprId, mode: SemanticMode) -> ExprId {
    let kind = arena.get(id).clone();
    match kind {
        ExprKind::Constant(_)
        | ExprKind::ScalarSymbol(_)
        | ExprKind::DimRef(_)
        | ExprKind::IndexRef(_) => id,

        ExprKind::TensorLoad { tensor, indices } => {
            let idxs: Vec<_> = indices.iter().map(|&i| canon_rec(arena, i, mode)).collect();
            arena.tensor_load(tensor, idxs)
        }

        ExprKind::Add(terms) => {
            let mut flat = Vec::new();
            let mut const_acc = Number::Int(0);
            let mut has_const = false;
            for t in terms {
                let t = canon_rec(arena, t, mode);
                flatten_add(arena, t, &mut flat, &mut const_acc, &mut has_const, mode);
            }
            // Fold constants
            if has_const && !const_acc.is_zero() {
                let c = arena.constant(const_acc);
                flat.insert(0, c);
            } else if flat.is_empty() && has_const {
                return arena.constant(const_acc);
            }
            // Remove nested neg folding: -(-x) handled in Neg
            // Sort operands in real/approximate
            if mode.allows_commutativity() {
                sort_by_structural_key(arena, &mut flat);
            }
            // Drop zeros
            flat.retain(|&e| !is_zero(arena, e));
            match flat.len() {
                0 => arena.zero(),
                1 => flat[0],
                _ => arena.add(flat),
            }
        }

        ExprKind::Mul(factors) => {
            let mut flat = Vec::new();
            let mut const_acc = Number::Int(1);
            let mut has_const = false;
            let mut zero = false;
            for f in factors {
                let f = canon_rec(arena, f, mode);
                flatten_mul(
                    arena,
                    f,
                    &mut flat,
                    &mut const_acc,
                    &mut has_const,
                    &mut zero,
                    mode,
                );
            }
            if zero {
                return arena.zero();
            }
            if has_const {
                if const_acc.is_zero() {
                    return arena.zero();
                }
                if !const_acc.is_one() {
                    let c = arena.constant(const_acc);
                    flat.insert(0, c);
                }
            }
            if mode.allows_commutativity() {
                sort_by_structural_key(arena, &mut flat);
            }
            match flat.len() {
                0 => arena.one(),
                1 => flat[0],
                _ => arena.mul(flat),
            }
        }

        ExprKind::Neg(e) => {
            let e = canon_rec(arena, e, mode);
            // --x => x
            if let ExprKind::Neg(inner) = arena.get(e) {
                return *inner;
            }
            // -c => constant
            if let ExprKind::Constant(n) = arena.get(e) {
                return arena.constant(n.negate());
            }
            // -(a+b+...) => (-a)+(-b)+...
            if let ExprKind::Add(terms) = arena.get(e).clone() {
                let negs: Vec<_> = terms.iter().map(|&t| arena.neg(t)).collect();
                let added = arena.add(negs);
                return canon_rec(arena, added, mode);
            }
            arena.neg(e)
        }

        ExprKind::Div {
            numerator,
            denominator,
        } => {
            let n = canon_rec(arena, numerator, mode);
            let d = canon_rec(arena, denominator, mode);
            if is_one(arena, d) {
                return n;
            }
            if is_zero(arena, n) {
                return arena.zero();
            }
            // constant / constant
            if let (ExprKind::Constant(a), ExprKind::Constant(b)) =
                (arena.get(n).clone(), arena.get(d).clone())
            {
                if let Some(r) = a.div(b) {
                    return arena.constant(r);
                }
            }
            arena.div(n, d)
        }

        ExprKind::Pow { base, exponent } => {
            let b = canon_rec(arena, base, mode);
            let e = canon_rec(arena, exponent, mode);
            if is_one(arena, e) {
                return b;
            }
            if is_zero(arena, e) {
                return arena.one();
            }
            if let (ExprKind::Constant(bv), ExprKind::Constant(ev)) =
                (arena.get(b).clone(), arena.get(e).clone())
            {
                if let Some(r) = bv.pow(ev) {
                    return arena.constant(r);
                }
            }
            arena.pow(b, e)
        }

        ExprKind::Call {
            function,
            arguments,
        } => {
            let args: Vec<_> = arguments
                .iter()
                .map(|&a| canon_rec(arena, a, mode))
                .collect();
            // Constant fold pure functions
            if let Some(folded) = try_fold_call(arena, function, &args) {
                return folded;
            }
            arena.call(function, args)
        }

        ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let start = canon_rec(arena, start, mode);
            let end = canon_rec(arena, end, mode);
            let body = canon_rec(arena, body, mode);
            // sum(i, 0) => 0
            if kind == ReductionKind::Sum && is_zero(arena, body) {
                return arena.zero();
            }
            arena.reduce(kind, binder, start, end, body)
        }

        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            let Predicate::Cmp { op, left, right } = arena.get_pred(condition).clone();
            let left = canon_rec(arena, left, mode);
            let right = canon_rec(arena, right, mode);
            let cond = arena.cmp(op, left, right);
            let t = canon_rec(arena, then_expr, mode);
            let e = canon_rec(arena, else_expr, mode);
            if t == e {
                return t;
            }
            arena.select(cond, t, e)
        }
    }
}

fn flatten_add(
    arena: &Arena,
    id: ExprId,
    out: &mut Vec<ExprId>,
    const_acc: &mut Number,
    has_const: &mut bool,
    _mode: SemanticMode,
) {
    match arena.get(id) {
        ExprKind::Add(terms) => {
            for &t in terms {
                flatten_add(arena, t, out, const_acc, has_const, _mode);
            }
        }
        ExprKind::Constant(n) => {
            *const_acc = const_acc.add(*n);
            *has_const = true;
        }
        ExprKind::Neg(inner) => {
            if let ExprKind::Constant(n) = arena.get(*inner) {
                *const_acc = const_acc.add(n.negate());
                *has_const = true;
            } else {
                out.push(id);
            }
        }
        _ => out.push(id),
    }
}

fn flatten_mul(
    arena: &Arena,
    id: ExprId,
    out: &mut Vec<ExprId>,
    const_acc: &mut Number,
    has_const: &mut bool,
    zero: &mut bool,
    _mode: SemanticMode,
) {
    match arena.get(id) {
        ExprKind::Mul(factors) => {
            for &f in factors {
                flatten_mul(arena, f, out, const_acc, has_const, zero, _mode);
            }
        }
        ExprKind::Constant(n) => {
            if n.is_zero() {
                *zero = true;
            }
            *const_acc = const_acc.mul(*n);
            *has_const = true;
        }
        _ => out.push(id),
    }
}

fn is_zero(arena: &Arena, id: ExprId) -> bool {
    matches!(arena.get(id), ExprKind::Constant(n) if n.is_zero())
}

fn is_one(arena: &Arena, id: ExprId) -> bool {
    matches!(arena.get(id), ExprKind::Constant(n) if n.is_one())
}

fn sort_by_structural_key(arena: &Arena, ids: &mut [ExprId]) {
    ids.sort_by_key(|&id| {
        let h = arena.structural_hash(id);
        (kind_rank(arena, id), h, id.0)
    });
}

fn kind_rank(arena: &Arena, id: ExprId) -> u8 {
    match arena.get(id) {
        ExprKind::Constant(_) => 0,
        ExprKind::DimRef(_) => 1,
        ExprKind::IndexRef(_) => 2,
        ExprKind::ScalarSymbol(_) => 3,
        ExprKind::TensorLoad { .. } => 4,
        ExprKind::Call { .. } => 5,
        ExprKind::Pow { .. } => 6,
        ExprKind::Div { .. } => 7,
        ExprKind::Mul(_) => 8,
        ExprKind::Neg(_) => 9,
        ExprKind::Add(_) => 10,
        ExprKind::Reduce { .. } => 11,
        ExprKind::Select { .. } => 12,
    }
}

fn try_fold_call(arena: &mut Arena, function: Function, args: &[ExprId]) -> Option<ExprId> {
    let vals: Vec<f64> = args
        .iter()
        .map(|&a| match arena.get(a) {
            ExprKind::Constant(n) => Some(n.as_f64()),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let result = match function {
        Function::Exp => vals[0].exp(),
        Function::Sqrt => {
            if vals[0] < 0.0 {
                return None;
            }
            vals[0].sqrt()
        }
        Function::Rsqrt => {
            if vals[0] <= 0.0 {
                return None;
            }
            1.0 / vals[0].sqrt()
        }
        Function::Reciprocal => {
            if vals[0] == 0.0 {
                return None;
            }
            1.0 / vals[0]
        }
        Function::Abs => vals[0].abs(),
        Function::Min => vals[0].min(vals[1]),
        Function::Max => vals[0].max(vals[1]),
    };
    if result.is_finite() {
        // Prefer int if whole
        if result.fract() == 0.0 && result.abs() < 1e15 {
            Some(arena.const_int(result as i64))
        } else {
            Some(arena.const_float(result))
        }
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pretty::pretty_expr;
    use crate::program::parse_and_lower;

    #[test]
    fn canonicalize_real_add_mul() {
        // b * a + 0 + 3 + 2  =>  5 + a * b  (sorted)
        let src = r#"
            dim N;
            index i in 0..N;
            tensor O[N]: f32;
            O[i] = b * a + 0 + 3 + 2;
        "#;
        let r = parse_and_lower(src);
        let mut prog = r.program.unwrap();
        let root = prog.assignments[0].value;
        let c = canonicalize(&mut prog.arena, &mut prog.symbols, root, SemanticMode::Real);
        let s = pretty_expr(&prog.arena, &prog.symbols, c);
        // Should contain 5 and a*b or b*a sorted
        assert!(s.contains('5'), "got {s}");
        assert!(s.contains('a') && s.contains('b'), "got {s}");
        assert!(!s.contains("+ 0"), "got {s}");
    }

    #[test]
    fn double_negation() {
        let src = "dim N; index i in 0..N; tensor O[N]: f32; O[i] = --a;";
        let r = parse_and_lower(src);
        let mut prog = r.program.unwrap();
        let root = prog.assignments[0].value;
        let c = canonicalize(&mut prog.arena, &mut prog.symbols, root, SemanticMode::Real);
        let s = pretty_expr(&prog.arena, &prog.symbols, c);
        assert_eq!(s, "a");
    }

    #[test]
    fn strict_preserves_order() {
        let src = "dim N; index i in 0..N; tensor O[N]: f32; O[i] = b + a;";
        let r = parse_and_lower(src);
        let mut prog = r.program.unwrap();
        let root = prog.assignments[0].value;
        let c = canonicalize(
            &mut prog.arena,
            &mut prog.symbols,
            root,
            SemanticMode::StrictFp,
        );
        let s = pretty_expr(&prog.arena, &prog.symbols, c);
        assert_eq!(s, "b + a");
    }
}
