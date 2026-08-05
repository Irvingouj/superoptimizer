//! Free/bound variable analysis, alpha-equivalence, and capture-avoiding substitution.

use std::collections::{BTreeSet, HashMap};

use crate::ir::{Arena, ExprId, ExprKind, Predicate, PredicateId};
use crate::symbols::{IndexId, SymbolTable};

/// Free index variables of an expression (not bound by a reduction in scope).
pub fn free_indices(arena: &Arena, root: ExprId) -> BTreeSet<IndexId> {
    let mut free = BTreeSet::new();
    free_indices_rec(arena, root, &mut BTreeSet::new(), &mut free);
    free
}

fn free_indices_rec(
    arena: &Arena,
    id: ExprId,
    bound: &mut BTreeSet<IndexId>,
    free: &mut BTreeSet<IndexId>,
) {
    match arena.get(id) {
        ExprKind::IndexRef(idx) => {
            if !bound.contains(idx) {
                free.insert(*idx);
            }
        }
        ExprKind::Constant(_) | ExprKind::ScalarSymbol(_) | ExprKind::DimRef(_) => {}
        ExprKind::TensorLoad { indices, .. } => {
            for &i in indices {
                free_indices_rec(arena, i, bound, free);
            }
        }
        ExprKind::Add(xs) | ExprKind::Mul(xs) => {
            for &x in xs {
                free_indices_rec(arena, x, bound, free);
            }
        }
        ExprKind::Neg(e) => free_indices_rec(arena, *e, bound, free),
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            free_indices_rec(arena, *numerator, bound, free);
            free_indices_rec(arena, *denominator, bound, free);
        }
        ExprKind::Pow { base, exponent } => {
            free_indices_rec(arena, *base, bound, free);
            free_indices_rec(arena, *exponent, bound, free);
        }
        ExprKind::Call { arguments, .. } => {
            for &a in arguments {
                free_indices_rec(arena, a, bound, free);
            }
        }
        ExprKind::Reduce {
            binder,
            start,
            end,
            body,
            ..
        } => {
            free_indices_rec(arena, *start, bound, free);
            free_indices_rec(arena, *end, bound, free);
            bound.insert(*binder);
            free_indices_rec(arena, *body, bound, free);
            bound.remove(binder);
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            free_pred(arena, *condition, bound, free);
            free_indices_rec(arena, *then_expr, bound, free);
            free_indices_rec(arena, *else_expr, bound, free);
        }
    }
}

fn free_pred(
    arena: &Arena,
    id: PredicateId,
    bound: &mut BTreeSet<IndexId>,
    free: &mut BTreeSet<IndexId>,
) {
    match arena.get_pred(id) {
        Predicate::Cmp { left, right, .. } => {
            free_indices_rec(arena, *left, bound, free);
            free_indices_rec(arena, *right, bound, free);
        }
    }
}

/// Bound index variables introduced by reductions in this expression.
pub fn bound_indices(arena: &Arena, root: ExprId) -> BTreeSet<IndexId> {
    let mut bound = BTreeSet::new();
    bound_indices_rec(arena, root, &mut bound);
    bound
}

fn bound_indices_rec(arena: &Arena, id: ExprId, bound: &mut BTreeSet<IndexId>) {
    match arena.get(id) {
        ExprKind::TensorLoad { indices, .. } => {
            for &i in indices {
                bound_indices_rec(arena, i, bound);
            }
        }
        ExprKind::Add(xs) | ExprKind::Mul(xs) => {
            for &x in xs {
                bound_indices_rec(arena, x, bound);
            }
        }
        ExprKind::Neg(e) => bound_indices_rec(arena, *e, bound),
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            bound_indices_rec(arena, *numerator, bound);
            bound_indices_rec(arena, *denominator, bound);
        }
        ExprKind::Pow { base, exponent } => {
            bound_indices_rec(arena, *base, bound);
            bound_indices_rec(arena, *exponent, bound);
        }
        ExprKind::Call { arguments, .. } => {
            for &a in arguments {
                bound_indices_rec(arena, a, bound);
            }
        }
        ExprKind::Reduce {
            binder,
            start,
            end,
            body,
            ..
        } => {
            bound.insert(*binder);
            bound_indices_rec(arena, *start, bound);
            bound_indices_rec(arena, *end, bound);
            bound_indices_rec(arena, *body, bound);
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            match arena.get_pred(*condition) {
                Predicate::Cmp { left, right, .. } => {
                    bound_indices_rec(arena, *left, bound);
                    bound_indices_rec(arena, *right, bound);
                }
            }
            bound_indices_rec(arena, *then_expr, bound);
            bound_indices_rec(arena, *else_expr, bound);
        }
        _ => {}
    }
}

/// Does `expr` depend on index `idx` (free occurrence)?
pub fn depends_on(arena: &Arena, expr: ExprId, idx: IndexId) -> bool {
    free_indices(arena, expr).contains(&idx)
}

/// Alpha-equivalence: expressions equal up to systematic renaming of bound indices.
pub fn alpha_eq(arena: &Arena, a: ExprId, b: ExprId) -> bool {
    alpha_eq_rec(arena, a, b, &HashMap::new(), &HashMap::new())
}

fn alpha_eq_rec(
    arena: &Arena,
    a: ExprId,
    b: ExprId,
    map_a: &HashMap<IndexId, u32>,
    map_b: &HashMap<IndexId, u32>,
) -> bool {
    use ExprKind::*;
    match (arena.get(a), arena.get(b)) {
        (Constant(x), Constant(y)) => x == y,
        (ScalarSymbol(x), ScalarSymbol(y)) => x == y,
        (DimRef(x), DimRef(y)) => x == y,
        (IndexRef(x), IndexRef(y)) => {
            let xa = map_a.get(x).copied();
            let yb = map_b.get(y).copied();
            match (xa, yb) {
                (Some(i), Some(j)) => i == j,
                (None, None) => x == y,
                _ => false,
            }
        }
        (
            TensorLoad {
                tensor: t1,
                indices: i1,
            },
            TensorLoad {
                tensor: t2,
                indices: i2,
            },
        ) => {
            t1 == t2
                && i1.len() == i2.len()
                && i1
                    .iter()
                    .zip(i2.iter())
                    .all(|(&x, &y)| alpha_eq_rec(arena, x, y, map_a, map_b))
        }
        (Add(xs), Add(ys)) | (Mul(xs), Mul(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(&x, &y)| alpha_eq_rec(arena, x, y, map_a, map_b))
        }
        (Neg(x), Neg(y)) => alpha_eq_rec(arena, *x, *y, map_a, map_b),
        (
            Div {
                numerator: n1,
                denominator: d1,
            },
            Div {
                numerator: n2,
                denominator: d2,
            },
        ) => {
            alpha_eq_rec(arena, *n1, *n2, map_a, map_b)
                && alpha_eq_rec(arena, *d1, *d2, map_a, map_b)
        }
        (
            Pow {
                base: b1,
                exponent: e1,
            },
            Pow {
                base: b2,
                exponent: e2,
            },
        ) => {
            alpha_eq_rec(arena, *b1, *b2, map_a, map_b)
                && alpha_eq_rec(arena, *e1, *e2, map_a, map_b)
        }
        (
            Call {
                function: f1,
                arguments: a1,
            },
            Call {
                function: f2,
                arguments: a2,
            },
        ) => {
            f1 == f2
                && a1.len() == a2.len()
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(&x, &y)| alpha_eq_rec(arena, x, y, map_a, map_b))
        }
        (
            Reduce {
                kind: k1,
                binder: bind1,
                start: s1,
                end: e1,
                body: body1,
            },
            Reduce {
                kind: k2,
                binder: bind2,
                start: s2,
                end: e2,
                body: body2,
            },
        ) => {
            if k1 != k2 {
                return false;
            }
            if !alpha_eq_rec(arena, *s1, *s2, map_a, map_b) {
                return false;
            }
            if !alpha_eq_rec(arena, *e1, *e2, map_a, map_b) {
                return false;
            }
            let depth = map_a.len() as u32;
            let mut ma = map_a.clone();
            let mut mb = map_b.clone();
            ma.insert(*bind1, depth);
            mb.insert(*bind2, depth);
            alpha_eq_rec(arena, *body1, *body2, &ma, &mb)
        }
        (
            Select {
                condition: c1,
                then_expr: t1,
                else_expr: e1,
            },
            Select {
                condition: c2,
                then_expr: t2,
                else_expr: e2,
            },
        ) => {
            alpha_pred_eq(arena, *c1, *c2, map_a, map_b)
                && alpha_eq_rec(arena, *t1, *t2, map_a, map_b)
                && alpha_eq_rec(arena, *e1, *e2, map_a, map_b)
        }
        _ => false,
    }
}

fn alpha_pred_eq(
    arena: &Arena,
    a: PredicateId,
    b: PredicateId,
    map_a: &HashMap<IndexId, u32>,
    map_b: &HashMap<IndexId, u32>,
) -> bool {
    match (arena.get_pred(a), arena.get_pred(b)) {
        (
            Predicate::Cmp {
                op: o1,
                left: l1,
                right: r1,
            },
            Predicate::Cmp {
                op: o2,
                left: l2,
                right: r2,
            },
        ) => {
            o1 == o2
                && alpha_eq_rec(arena, *l1, *l2, map_a, map_b)
                && alpha_eq_rec(arena, *r1, *r2, map_a, map_b)
        }
    }
}

/// Capture-avoiding substitution: replace free occurrences of `from` with `to`.
/// When substituting under a binder that would capture free indices of `to`,
/// the binder is alpha-renamed to a fresh id.
pub fn substitute(
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    root: ExprId,
    from: IndexId,
    to: ExprId,
) -> ExprId {
    let to_free = free_indices(arena, to);
    subst_rec(arena, symbols, root, from, to, &to_free)
}

fn subst_rec(
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    id: ExprId,
    from: IndexId,
    to: ExprId,
    to_free: &BTreeSet<IndexId>,
) -> ExprId {
    // Clone kind first to avoid borrow issues
    let kind = arena.get(id).clone();
    match kind {
        ExprKind::IndexRef(idx) if idx == from => to,
        ExprKind::IndexRef(_)
        | ExprKind::Constant(_)
        | ExprKind::ScalarSymbol(_)
        | ExprKind::DimRef(_) => id,
        ExprKind::TensorLoad { tensor, indices } => {
            let new_idx: Vec<_> = indices
                .iter()
                .map(|&i| subst_rec(arena, symbols, i, from, to, to_free))
                .collect();
            if new_idx == indices {
                id
            } else {
                arena.tensor_load(tensor, new_idx)
            }
        }
        ExprKind::Add(xs) => {
            let ys: Vec<_> = xs
                .iter()
                .map(|&x| subst_rec(arena, symbols, x, from, to, to_free))
                .collect();
            if ys == xs { id } else { arena.add(ys) }
        }
        ExprKind::Mul(xs) => {
            let ys: Vec<_> = xs
                .iter()
                .map(|&x| subst_rec(arena, symbols, x, from, to, to_free))
                .collect();
            if ys == xs { id } else { arena.mul(ys) }
        }
        ExprKind::Neg(e) => {
            let e2 = subst_rec(arena, symbols, e, from, to, to_free);
            if e2 == e { id } else { arena.neg(e2) }
        }
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            let n = subst_rec(arena, symbols, numerator, from, to, to_free);
            let d = subst_rec(arena, symbols, denominator, from, to, to_free);
            if n == numerator && d == denominator {
                id
            } else {
                arena.div(n, d)
            }
        }
        ExprKind::Pow { base, exponent } => {
            let b = subst_rec(arena, symbols, base, from, to, to_free);
            let e = subst_rec(arena, symbols, exponent, from, to, to_free);
            if b == base && e == exponent {
                id
            } else {
                arena.pow(b, e)
            }
        }
        ExprKind::Call {
            function,
            arguments,
        } => {
            let args: Vec<_> = arguments
                .iter()
                .map(|&a| subst_rec(arena, symbols, a, from, to, to_free))
                .collect();
            if args == arguments {
                id
            } else {
                arena.call(function, args)
            }
        }
        ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let start2 = subst_rec(arena, symbols, start, from, to, to_free);
            let end2 = subst_rec(arena, symbols, end, from, to, to_free);
            if binder == from {
                // Shadowed: do not substitute in body
                if start2 == start && end2 == end {
                    id
                } else {
                    arena.reduce(kind, binder, start2, end2, body)
                }
            } else if to_free.contains(&binder) {
                // Would capture: alpha-rename binder
                let name = symbols.index_name(binder).to_string();
                let fresh =
                    symbols.fresh_binder(name, crate::diagnostics::SourceLocation::unknown());
                let fresh_ref = arena.index_ref(fresh);
                // Replace binder with fresh in body first (no capture concern for self-rename)
                let body_renamed = rename_binder(arena, body, binder, fresh);
                let body2 = subst_rec(arena, symbols, body_renamed, from, to, to_free);
                // silence unused
                let _ = fresh_ref;
                arena.reduce(kind, fresh, start2, end2, body2)
            } else {
                let body2 = subst_rec(arena, symbols, body, from, to, to_free);
                if start2 == start && end2 == end && body2 == body {
                    id
                } else {
                    arena.reduce(kind, binder, start2, end2, body2)
                }
            }
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            let cond2 = subst_pred(arena, symbols, condition, from, to, to_free);
            let t2 = subst_rec(arena, symbols, then_expr, from, to, to_free);
            let e2 = subst_rec(arena, symbols, else_expr, from, to, to_free);
            if cond2 == condition && t2 == then_expr && e2 == else_expr {
                id
            } else {
                arena.select(cond2, t2, e2)
            }
        }
    }
}

fn rename_binder(arena: &mut Arena, id: ExprId, from: IndexId, to: IndexId) -> ExprId {
    let kind = arena.get(id).clone();
    match kind {
        ExprKind::IndexRef(idx) if idx == from => arena.index_ref(to),
        ExprKind::IndexRef(_)
        | ExprKind::Constant(_)
        | ExprKind::ScalarSymbol(_)
        | ExprKind::DimRef(_) => id,
        ExprKind::TensorLoad { tensor, indices } => {
            let new_idx: Vec<_> = indices
                .iter()
                .map(|&i| rename_binder(arena, i, from, to))
                .collect();
            arena.tensor_load(tensor, new_idx)
        }
        ExprKind::Add(xs) => {
            let ys: Vec<_> = xs
                .iter()
                .map(|&x| rename_binder(arena, x, from, to))
                .collect();
            arena.add(ys)
        }
        ExprKind::Mul(xs) => {
            let ys: Vec<_> = xs
                .iter()
                .map(|&x| rename_binder(arena, x, from, to))
                .collect();
            arena.mul(ys)
        }
        ExprKind::Neg(e) => {
            let e2 = rename_binder(arena, e, from, to);
            arena.neg(e2)
        }
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            let n = rename_binder(arena, numerator, from, to);
            let d = rename_binder(arena, denominator, from, to);
            arena.div(n, d)
        }
        ExprKind::Pow { base, exponent } => {
            let b = rename_binder(arena, base, from, to);
            let e = rename_binder(arena, exponent, from, to);
            arena.pow(b, e)
        }
        ExprKind::Call {
            function,
            arguments,
        } => {
            let args: Vec<_> = arguments
                .iter()
                .map(|&a| rename_binder(arena, a, from, to))
                .collect();
            arena.call(function, args)
        }
        ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let start2 = rename_binder(arena, start, from, to);
            let end2 = rename_binder(arena, end, from, to);
            if binder == from {
                arena.reduce(kind, binder, start2, end2, body)
            } else {
                let body2 = rename_binder(arena, body, from, to);
                arena.reduce(kind, binder, start2, end2, body2)
            }
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            let Predicate::Cmp { op, left, right } = arena.get_pred(condition).clone();
            let l = rename_binder(arena, left, from, to);
            let r = rename_binder(arena, right, from, to);
            let cond2 = arena.cmp(op, l, r);
            let t2 = rename_binder(arena, then_expr, from, to);
            let e2 = rename_binder(arena, else_expr, from, to);
            arena.select(cond2, t2, e2)
        }
    }
}

fn subst_pred(
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    id: PredicateId,
    from: IndexId,
    to: ExprId,
    to_free: &BTreeSet<IndexId>,
) -> PredicateId {
    let Predicate::Cmp { op, left, right } = arena.get_pred(id).clone();
    let l = subst_rec(arena, symbols, left, from, to, to_free);
    let r = subst_rec(arena, symbols, right, from, to, to_free);
    if l == left && r == right {
        id
    } else {
        arena.cmp(op, l, r)
    }
}

/// Canonical alpha-normalization of bound names for hashing/printing stability.
/// Returns a new expression with binders renumbered in preorder.
pub fn alpha_normalize(arena: &mut Arena, symbols: &mut SymbolTable, root: ExprId) -> ExprId {
    let mut counter = 0u32;
    alpha_norm_rec(arena, symbols, root, &HashMap::new(), &mut counter)
}

fn alpha_norm_rec(
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    id: ExprId,
    map: &HashMap<IndexId, IndexId>,
    counter: &mut u32,
) -> ExprId {
    let kind = arena.get(id).clone();
    match kind {
        ExprKind::IndexRef(idx) => {
            if let Some(&mapped) = map.get(&idx) {
                arena.index_ref(mapped)
            } else {
                id
            }
        }
        ExprKind::Constant(_) | ExprKind::ScalarSymbol(_) | ExprKind::DimRef(_) => id,
        ExprKind::TensorLoad { tensor, indices } => {
            let idxs: Vec<_> = indices
                .iter()
                .map(|&i| alpha_norm_rec(arena, symbols, i, map, counter))
                .collect();
            arena.tensor_load(tensor, idxs)
        }
        ExprKind::Add(xs) => {
            let ys: Vec<_> = xs
                .iter()
                .map(|&x| alpha_norm_rec(arena, symbols, x, map, counter))
                .collect();
            arena.add(ys)
        }
        ExprKind::Mul(xs) => {
            let ys: Vec<_> = xs
                .iter()
                .map(|&x| alpha_norm_rec(arena, symbols, x, map, counter))
                .collect();
            arena.mul(ys)
        }
        ExprKind::Neg(e) => {
            let e2 = alpha_norm_rec(arena, symbols, e, map, counter);
            arena.neg(e2)
        }
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            let n = alpha_norm_rec(arena, symbols, numerator, map, counter);
            let d = alpha_norm_rec(arena, symbols, denominator, map, counter);
            arena.div(n, d)
        }
        ExprKind::Pow { base, exponent } => {
            let b = alpha_norm_rec(arena, symbols, base, map, counter);
            let e = alpha_norm_rec(arena, symbols, exponent, map, counter);
            arena.pow(b, e)
        }
        ExprKind::Call {
            function,
            arguments,
        } => {
            let args: Vec<_> = arguments
                .iter()
                .map(|&a| alpha_norm_rec(arena, symbols, a, map, counter))
                .collect();
            arena.call(function, args)
        }
        ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let start2 = alpha_norm_rec(arena, symbols, start, map, counter);
            let end2 = alpha_norm_rec(arena, symbols, end, map, counter);
            let fresh_name = format!("_i{counter}");
            *counter += 1;
            let fresh =
                symbols.fresh_binder(fresh_name, crate::diagnostics::SourceLocation::unknown());
            let mut map2 = map.clone();
            map2.insert(binder, fresh);
            let body2 = alpha_norm_rec(arena, symbols, body, &map2, counter);
            arena.reduce(kind, fresh, start2, end2, body2)
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            let Predicate::Cmp { op, left, right } = arena.get_pred(condition).clone();
            let l = alpha_norm_rec(arena, symbols, left, map, counter);
            let r = alpha_norm_rec(arena, symbols, right, map, counter);
            let c = arena.cmp(op, l, r);
            let t = alpha_norm_rec(arena, symbols, then_expr, map, counter);
            let e = alpha_norm_rec(arena, symbols, else_expr, map, counter);
            arena.select(c, t, e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::parse_and_lower;

    #[test]
    fn free_vars_basic() {
        let r = parse_and_lower(
            "dim N; index i in 0..N; index j in 0..N; tensor X[N]: f32; tensor O[N]: f32; O[i] = X[i] + X[j];",
        );
        let prog = r.program.unwrap();
        let free = free_indices(&prog.arena, prog.assignments[0].value);
        assert_eq!(free.len(), 2);
    }

    #[test]
    fn free_vars_bound_by_sum() {
        let r = parse_and_lower(
            "dim N; index i in 0..N; tensor X[N]: f32; tensor O[1]: f32; O[0] = sum(i in 0..N, X[i]);",
        );
        let prog = r.program.unwrap();
        let free = free_indices(&prog.arena, prog.assignments[0].value);
        // binder i is bound; no free indices
        assert!(free.is_empty(), "{free:?}");
    }

    #[test]
    fn alpha_equivalence_nested() {
        let r = parse_and_lower(
            r#"
            dim N; dim M;
            tensor X[N]: f32;
            tensor O[1]: f32;
            O[0] = sum(i in 0..N, sum(j in 0..M, X[i]));
            "#,
        );
        let mut prog = r.program.unwrap();
        let e1 = prog.assignments[0].value;
        // Manually build equivalent with different binder ids via alpha_normalize
        let e2 = alpha_normalize(&mut prog.arena, &mut prog.symbols, e1);
        assert!(alpha_eq(&prog.arena, e1, e2));
    }

    #[test]
    fn substitution_no_capture() {
        let r = parse_and_lower(
            r#"
            dim N;
            index k in 0..N;
            tensor X[N]: f32;
            tensor O[1]: f32;
            O[0] = sum(i in 0..N, X[i]);
            "#,
        );
        let mut prog = r.program.unwrap();
        let root = prog.assignments[0].value;
        // Get binder of sum
        let ExprKind::Reduce { binder, body, .. } = prog.arena.get(root).clone() else {
            panic!();
        };
        // body is X[i]; free of body is {binder}
        assert!(depends_on(&prog.arena, body, binder));
        // substitute free k into ... nothing free of k in root
        let k = prog.symbols.lookup_index("k").unwrap();
        let kref = prog.arena.index_ref(k);
        let _ = substitute(&mut prog.arena, &mut prog.symbols, root, k, kref);
    }
}
