//! Pretty-printing of IR expressions and programs.

use crate::ir::{Arena, ExprId, ExprKind, Predicate, ReductionKind};
use crate::program::Program;
use crate::symbols::SymbolTable;

pub fn pretty_expr(arena: &Arena, symbols: &SymbolTable, id: ExprId) -> String {
    pretty_prec(arena, symbols, id, 0)
}

/// precedence: 0 = add, 1 = mul, 2 = unary/pow, 3 = primary
fn pretty_prec(arena: &Arena, symbols: &SymbolTable, id: ExprId, prec: u8) -> String {
    match arena.get(id) {
        ExprKind::Constant(n) => n.to_string(),
        ExprKind::ScalarSymbol(s) => symbols.symbol_name(*s).to_string(),
        ExprKind::DimRef(d) => symbols.dim_name(*d).to_string(),
        ExprKind::IndexRef(i) => symbols.index_name(*i).to_string(),
        ExprKind::TensorLoad { tensor, indices } => {
            let name = symbols.tensor_name(*tensor);
            let idxs: Vec<_> = indices
                .iter()
                .map(|&i| pretty_prec(arena, symbols, i, 0))
                .collect();
            format!("{name}[{}]", idxs.join(", "))
        }
        ExprKind::Add(terms) => {
            if terms.is_empty() {
                return "0".into();
            }
            let mut parts = Vec::new();
            for (i, &t) in terms.iter().enumerate() {
                if let ExprKind::Neg(inner) = arena.get(t) {
                    let s = pretty_prec(arena, symbols, *inner, 1);
                    if i == 0 {
                        parts.push(format!("-{s}"));
                    } else {
                        parts.push(format!("- {s}"));
                    }
                } else {
                    let s = pretty_prec(arena, symbols, t, 1);
                    if i == 0 {
                        parts.push(s);
                    } else {
                        parts.push(format!("+ {s}"));
                    }
                }
            }
            let body = parts.join(" ");
            if prec > 0 { format!("({body})") } else { body }
        }
        ExprKind::Mul(factors) => {
            if factors.is_empty() {
                return "1".into();
            }
            let body = factors
                .iter()
                .map(|&f| pretty_prec(arena, symbols, f, 2))
                .collect::<Vec<_>>()
                .join(" * ");
            if prec > 1 { format!("({body})") } else { body }
        }
        ExprKind::Neg(e) => {
            let s = pretty_prec(arena, symbols, *e, 2);
            let body = format!("-{s}");
            if prec > 2 { format!("({body})") } else { body }
        }
        ExprKind::Div {
            numerator,
            denominator,
        } => {
            let n = pretty_prec(arena, symbols, *numerator, 2);
            let d = pretty_prec(arena, symbols, *denominator, 2);
            let body = format!("{n} / {d}");
            if prec > 1 { format!("({body})") } else { body }
        }
        ExprKind::Pow { base, exponent } => {
            let b = pretty_prec(arena, symbols, *base, 3);
            let e = pretty_prec(arena, symbols, *exponent, 2);
            let body = format!("{b}^{e}");
            if prec > 2 { format!("({body})") } else { body }
        }
        ExprKind::Call {
            function,
            arguments,
        } => {
            let args: Vec<_> = arguments
                .iter()
                .map(|&a| pretty_prec(arena, symbols, a, 0))
                .collect();
            format!("{}({})", function.name(), args.join(", "))
        }
        ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let bname = symbols.index_name(*binder);
            let s = pretty_prec(arena, symbols, *start, 0);
            let e = pretty_prec(arena, symbols, *end, 0);
            let body_s = pretty_prec(arena, symbols, *body, 0);
            let k = match kind {
                ReductionKind::Sum => "sum",
                ReductionKind::Max => "max",
            };
            format!("{k}({bname} in {s}..{e}, {body_s})")
        }
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => {
            let cond = match arena.get_pred(*condition) {
                Predicate::Cmp { op, left, right } => {
                    let l = pretty_prec(arena, symbols, *left, 0);
                    let r = pretty_prec(arena, symbols, *right, 0);
                    format!("{l} {} {r}", op.as_str())
                }
            };
            let t = pretty_prec(arena, symbols, *then_expr, 0);
            let e = pretty_prec(arena, symbols, *else_expr, 0);
            format!("select({cond}, {t}, {e})")
        }
    }
}

pub fn pretty_program(program: &Program) -> String {
    let mut out = String::new();
    for d in program.symbols.dims() {
        out.push_str(&format!("dim {};\n", d.name));
    }
    for gi in &program.global_indices {
        let name = program.symbols.index_name(gi.index);
        let s = pretty_expr(&program.arena, &program.symbols, gi.start);
        let e = pretty_expr(&program.arena, &program.symbols, gi.end);
        out.push_str(&format!("index {name} in {s}..{e};\n"));
    }
    for t in program.symbols.tensors() {
        let shape: Vec<_> = t
            .shape
            .iter()
            .map(|axis| match axis {
                crate::symbols::Axis::Dim(d) => program.symbols.dim_name(*d).to_string(),
                crate::symbols::Axis::Const(n) => n.to_string(),
            })
            .collect();
        out.push_str(&format!(
            "tensor {}[{}]: {};\n",
            t.name,
            shape.join(", "),
            t.dtype
        ));
    }
    for a in &program.assignments {
        let tname = program.symbols.tensor_name(a.target);
        let idxs: Vec<_> = a
            .indices
            .iter()
            .map(|i| match i {
                crate::program::AssignIndex::Var(id) => program.symbols.index_name(*id).to_string(),
                crate::program::AssignIndex::Const(c) => c.to_string(),
            })
            .collect();
        let val = pretty_expr(&program.arena, &program.symbols, a.value);
        out.push_str(&format!("{tname}[{}] = {val};\n", idxs.join(", ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::parse_and_lower;

    #[test]
    fn pretty_round_readable() {
        let r = parse_and_lower(
            "dim N; index i in 0..N; tensor A[N]: f32; tensor O[N]: f32; O[i] = A[i] * 2 + 1;",
        );
        let prog = r.program.unwrap();
        let s = pretty_expr(&prog.arena, &prog.symbols, prog.assignments[0].value);
        assert!(s.contains("A[i]"), "{s}");
        assert!(s.contains('2'), "{s}");
    }
}
