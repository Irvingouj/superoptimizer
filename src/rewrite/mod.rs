//! Rewrite rules and semantic modes.

pub mod rules;

use crate::ir::{Arena, ExprId};
use crate::symbols::SymbolTable;

pub use rules::{RuleGroup, all_rules};

/// Semantic mode controlling which rewrites are legal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SemanticMode {
    /// Conservative floating-point: no reassociation or distributivity.
    StrictFp,
    /// Mathematical real arithmetic: associativity, commutativity, distributivity OK.
    Real,
    /// May intentionally change numeric results; rules carry error metadata.
    Approximate,
}

impl SemanticMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "strict-fp" | "strict" => Some(Self::StrictFp),
            "real" => Some(Self::Real),
            "approximate" | "approx" => Some(Self::Approximate),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::StrictFp => "strict-fp",
            Self::Real => "real",
            Self::Approximate => "approximate",
        }
    }

    pub fn allows_commutativity(self) -> bool {
        matches!(self, Self::Real | Self::Approximate)
    }

    pub fn allows_associativity(self) -> bool {
        matches!(self, Self::Real | Self::Approximate)
    }

    pub fn allows_distributivity(self) -> bool {
        matches!(self, Self::Real | Self::Approximate)
    }
}

impl std::fmt::Display for SemanticMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// Semantic class of a rewrite rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticClass {
    /// Preserves results under the strict-fp contract.
    StrictExact,
    /// Exact over real numbers; may change FP results via reassociation.
    RealExact,
    /// Intentionally approximate.
    Approximate,
}

impl SemanticClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StrictExact => "strict-exact",
            Self::RealExact => "real-exact",
            Self::Approximate => "approximate",
        }
    }

    pub fn allowed_in(self, mode: SemanticMode) -> bool {
        matches!(
            (self, mode),
            (Self::StrictExact, _)
                | (
                    Self::RealExact,
                    SemanticMode::Real | SemanticMode::Approximate
                )
                | (Self::Approximate, SemanticMode::Approximate)
        )
    }
}

/// Metadata for approximate rules.
#[derive(Debug, Clone)]
pub struct ApproximateMeta {
    pub preconditions: &'static str,
    pub valid_domain: &'static str,
    pub estimated_cost_effect: &'static str,
    pub error_description: &'static str,
    pub monotonicity: Option<&'static str>,
}

/// A single rewrite application result.
#[derive(Debug, Clone)]
pub struct RewriteStep {
    pub rule_name: String,
    pub matched: ExprId,
    pub replacement: ExprId,
    pub explanation: String,
    pub side_conditions: String,
    pub semantic_class: String,
    pub cost_before: f64,
    pub cost_after: f64,
}

/// Trait implemented by rewrite rules.
pub trait RewriteRule: Send + Sync {
    fn name(&self) -> &str;
    fn semantic_class(&self) -> SemanticClass;
    fn group(&self) -> RuleGroup;
    fn approximate_meta(&self) -> Option<&ApproximateMeta> {
        None
    }

    /// Apply at the root of `expr`. Returns zero or more replacements with explanations.
    fn apply(
        &self,
        arena: &mut Arena,
        symbols: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication>;
}

#[derive(Debug, Clone)]
pub struct RewriteApplication {
    pub replacement: ExprId,
    pub explanation: String,
    pub side_conditions: String,
}

/// Apply all enabled rules at every subexpression of `root` (one layer of search).
pub fn apply_all_at_subexprs(
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    root: ExprId,
    rules: &[&dyn RewriteRule],
    mode: SemanticMode,
) -> Vec<(ExprId, RewriteStep)> {
    let mut results = Vec::new();
    let mut stack = vec![root];
    let mut visited = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        // Push children
        push_children(arena, id, &mut stack);

        for rule in rules {
            if !rule.semantic_class().allowed_in(mode) {
                continue;
            }
            let apps = rule.apply(arena, symbols, id, mode);
            for app in apps {
                // Rebuild root with this subexpression replaced
                let new_root = if id == root {
                    app.replacement
                } else {
                    replace_subexpr(arena, root, id, app.replacement)
                };
                results.push((
                    new_root,
                    RewriteStep {
                        rule_name: rule.name().to_string(),
                        matched: id,
                        replacement: app.replacement,
                        explanation: app.explanation,
                        side_conditions: app.side_conditions,
                        semantic_class: rule.semantic_class().as_str().to_string(),
                        cost_before: 0.0,
                        cost_after: 0.0,
                    },
                ));
            }
        }
    }
    results
}

fn push_children(arena: &Arena, id: ExprId, stack: &mut Vec<ExprId>) {
    use crate::ir::ExprKind::*;
    match arena.get(id) {
        TensorLoad { indices, .. } => stack.extend(indices.iter().copied()),
        Add(xs) | Mul(xs) => stack.extend(xs.iter().copied()),
        Neg(e) => stack.push(*e),
        Div {
            numerator,
            denominator,
        } => {
            stack.push(*numerator);
            stack.push(*denominator);
        }
        Pow { base, exponent } => {
            stack.push(*base);
            stack.push(*exponent);
        }
        Call { arguments, .. } => stack.extend(arguments.iter().copied()),
        Reduce {
            start, end, body, ..
        } => {
            stack.push(*start);
            stack.push(*end);
            stack.push(*body);
        }
        Select {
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

/// Replace every occurrence of `from` with `to` in the expression tree rooted at `root`.
pub fn replace_subexpr(arena: &mut Arena, root: ExprId, from: ExprId, to: ExprId) -> ExprId {
    if root == from {
        return to;
    }
    let kind = arena.get(root).clone();
    use crate::ir::ExprKind::*;
    match kind {
        Constant(_) | ScalarSymbol(_) | DimRef(_) | IndexRef(_) => root,
        TensorLoad { tensor, indices } => {
            let idxs: Vec<_> = indices
                .iter()
                .map(|&i| replace_subexpr(arena, i, from, to))
                .collect();
            arena.tensor_load(tensor, idxs)
        }
        Add(xs) => {
            let ys: Vec<_> = xs
                .iter()
                .map(|&x| replace_subexpr(arena, x, from, to))
                .collect();
            arena.add(ys)
        }
        Mul(xs) => {
            let ys: Vec<_> = xs
                .iter()
                .map(|&x| replace_subexpr(arena, x, from, to))
                .collect();
            arena.mul(ys)
        }
        Neg(e) => {
            let e2 = replace_subexpr(arena, e, from, to);
            arena.neg(e2)
        }
        Div {
            numerator,
            denominator,
        } => {
            let n = replace_subexpr(arena, numerator, from, to);
            let d = replace_subexpr(arena, denominator, from, to);
            arena.div(n, d)
        }
        Pow { base, exponent } => {
            let b = replace_subexpr(arena, base, from, to);
            let e = replace_subexpr(arena, exponent, from, to);
            arena.pow(b, e)
        }
        Call {
            function,
            arguments,
        } => {
            let args: Vec<_> = arguments
                .iter()
                .map(|&a| replace_subexpr(arena, a, from, to))
                .collect();
            arena.call(function, args)
        }
        Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => {
            let s = replace_subexpr(arena, start, from, to);
            let e = replace_subexpr(arena, end, from, to);
            let b = replace_subexpr(arena, body, from, to);
            arena.reduce(kind, binder, s, e, b)
        }
        Select {
            condition,
            then_expr,
            else_expr,
        } => {
            let Predicate::Cmp { op, left, right } = arena.get_pred(condition).clone();
            let l = replace_subexpr(arena, left, from, to);
            let r = replace_subexpr(arena, right, from, to);
            let c = arena.cmp(op, l, r);
            let t = replace_subexpr(arena, then_expr, from, to);
            let e = replace_subexpr(arena, else_expr, from, to);
            arena.select(c, t, e)
        }
    }
}

use crate::ir::Predicate;
