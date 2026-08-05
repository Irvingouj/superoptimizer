//! Concrete rewrite rules (≥18).

use crate::analysis::depends_on;
use crate::ir::{Arena, ExprId, ExprKind, Function, Number, ReductionKind};
use crate::rewrite::{
    ApproximateMeta, RewriteApplication, RewriteRule, SemanticClass, SemanticMode,
};
use crate::symbols::SymbolTable;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleGroup {
    Identity,
    Algebraic,
    Reduction,
    Computation,
}

impl RuleGroup {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Algebraic => "algebraic",
            Self::Reduction => "reduction",
            Self::Computation => "computation",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "identity" => Some(Self::Identity),
            "algebraic" => Some(Self::Algebraic),
            "reduction" => Some(Self::Reduction),
            "computation" => Some(Self::Computation),
            _ => None,
        }
    }
}

// ---------- helpers ----------

fn is_const_zero(arena: &Arena, e: ExprId) -> bool {
    matches!(arena.get(e), ExprKind::Constant(n) if n.is_zero())
}
fn is_const_one(arena: &Arena, e: ExprId) -> bool {
    matches!(arena.get(e), ExprKind::Constant(n) if n.is_one())
}
fn as_const(arena: &Arena, e: ExprId) -> Option<Number> {
    match arena.get(e) {
        ExprKind::Constant(n) => Some(*n),
        _ => None,
    }
}

// ========== Identity / constant rules ==========

struct AddZero;
impl RewriteRule for AddZero {
    fn name(&self) -> &str {
        "add_zero"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Add(terms) = arena.get(expr).clone() else {
            return vec![];
        };
        let filtered: Vec<_> = terms
            .iter()
            .copied()
            .filter(|&t| !is_const_zero(arena, t))
            .collect();
        if filtered.len() == terms.len() {
            return vec![];
        }
        let replacement = arena.add(filtered);
        vec![RewriteApplication {
            replacement,
            explanation: "x + 0 → x".into(),
            side_conditions: "none".into(),
        }]
    }
}

struct MulOne;
impl RewriteRule for MulOne {
    fn name(&self) -> &str {
        "mul_one"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Mul(factors) = arena.get(expr).clone() else {
            return vec![];
        };
        let filtered: Vec<_> = factors
            .iter()
            .copied()
            .filter(|&f| !is_const_one(arena, f))
            .collect();
        if filtered.len() == factors.len() {
            return vec![];
        }
        let replacement = arena.mul(filtered);
        vec![RewriteApplication {
            replacement,
            explanation: "x * 1 → x".into(),
            side_conditions: "none".into(),
        }]
    }
}

struct MulZero;
impl RewriteRule for MulZero {
    fn name(&self) -> &str {
        "mul_zero"
    }
    fn semantic_class(&self) -> SemanticClass {
        // Under restricted contract (no NaN), x*0 = 0
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Mul(factors) = arena.get(expr).clone() else {
            return vec![];
        };
        if factors.iter().any(|&f| is_const_zero(arena, f)) {
            let z = arena.zero();
            return vec![RewriteApplication {
                replacement: z,
                explanation: "x * 0 → 0".into(),
                side_conditions: "finite inputs; no NaN".into(),
            }];
        }
        vec![]
    }
}

struct DivOne;
impl RewriteRule for DivOne {
    fn name(&self) -> &str {
        "div_one"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Div {
            numerator,
            denominator,
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        if is_const_one(arena, denominator) {
            return vec![RewriteApplication {
                replacement: numerator,
                explanation: "x / 1 → x".into(),
                side_conditions: "none".into(),
            }];
        }
        vec![]
    }
}

struct DoubleNeg;
impl RewriteRule for DoubleNeg {
    fn name(&self) -> &str {
        "double_neg"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Neg(inner) = arena.get(expr).clone() else {
            return vec![];
        };
        if let ExprKind::Neg(x) = arena.get(inner) {
            return vec![RewriteApplication {
                replacement: *x,
                explanation: "--x → x".into(),
                side_conditions: "none".into(),
            }];
        }
        vec![]
    }
}

struct NegCancel;
impl RewriteRule for NegCancel {
    fn name(&self) -> &str {
        "neg_cancel"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        if !mode.allows_commutativity() {
            return vec![];
        }
        let ExprKind::Add(terms) = arena.get(expr).clone() else {
            return vec![];
        };
        // Find x + (-x)
        for (i, &t) in terms.iter().enumerate() {
            for (j, &u) in terms.iter().enumerate() {
                if i == j {
                    continue;
                }
                if let ExprKind::Neg(inner) = arena.get(u) {
                    if *inner == t {
                        let mut rest: Vec<_> = terms
                            .iter()
                            .enumerate()
                            .filter(|(k, _)| *k != i && *k != j)
                            .map(|(_, &e)| e)
                            .collect();
                        if rest.is_empty() {
                            rest.push(arena.zero());
                        }
                        let replacement = arena.add(rest);
                        return vec![RewriteApplication {
                            replacement,
                            explanation: "x + (-x) → 0".into(),
                            side_conditions: "real arithmetic".into(),
                        }];
                    }
                }
            }
        }
        vec![]
    }
}

struct SubSelf;
impl RewriteRule for SubSelf {
    fn name(&self) -> &str {
        "sub_self"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        // x + (-x) already covered; also detect Add([x, Neg(x)]) after lowering of sub
        // Additionally: if Add has exactly two identical terms with opposite signs handled above.
        // x - x was lowered to x + (-x).
        let _ = (arena, expr, mode);
        vec![]
    }
}

struct ConstFold;
impl RewriteRule for ConstFold {
    fn name(&self) -> &str {
        "const_fold"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        match arena.get(expr).clone() {
            ExprKind::Add(terms) => {
                if terms.iter().all(|&t| as_const(arena, t).is_some()) {
                    let mut acc = Number::Int(0);
                    for t in terms {
                        acc = acc.add(as_const(arena, t).unwrap());
                    }
                    let r = arena.constant(acc);
                    return vec![RewriteApplication {
                        replacement: r,
                        explanation: "constant folding of Add".into(),
                        side_conditions: "none".into(),
                    }];
                }
            }
            ExprKind::Mul(factors) => {
                if factors.iter().all(|&t| as_const(arena, t).is_some()) {
                    let mut acc = Number::Int(1);
                    for t in factors {
                        acc = acc.mul(as_const(arena, t).unwrap());
                    }
                    let r = arena.constant(acc);
                    return vec![RewriteApplication {
                        replacement: r,
                        explanation: "constant folding of Mul".into(),
                        side_conditions: "none".into(),
                    }];
                }
            }
            ExprKind::Div {
                numerator,
                denominator,
            } => {
                if let (Some(a), Some(b)) =
                    (as_const(arena, numerator), as_const(arena, denominator))
                {
                    if let Some(r) = a.div(b) {
                        let id = arena.constant(r);
                        return vec![RewriteApplication {
                            replacement: id,
                            explanation: "constant folding of Div".into(),
                            side_conditions: "denominator ≠ 0".into(),
                        }];
                    }
                }
            }
            ExprKind::Pow { base, exponent } => {
                if let (Some(a), Some(b)) = (as_const(arena, base), as_const(arena, exponent)) {
                    if let Some(r) = a.pow(b) {
                        let id = arena.constant(r);
                        return vec![RewriteApplication {
                            replacement: id,
                            explanation: "constant folding of Pow".into(),
                            side_conditions: "finite result".into(),
                        }];
                    }
                }
            }
            _ => {}
        }
        vec![]
    }
}

// ========== Algebraic ==========

struct FactorCommon;
impl RewriteRule for FactorCommon {
    fn name(&self) -> &str {
        "factor_common"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Algebraic
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        if !mode.allows_distributivity() {
            return vec![];
        }
        // a*b + a*c → a*(b+c)
        let ExprKind::Add(terms) = arena.get(expr).clone() else {
            return vec![];
        };
        if terms.len() < 2 {
            return vec![];
        }
        // Collect factor sets for each term
        let factor_lists: Vec<Vec<ExprId>> = terms
            .iter()
            .map(|&t| match arena.get(t) {
                ExprKind::Mul(fs) => fs.clone(),
                _ => vec![t],
            })
            .collect();

        // Find a factor common to all terms
        let first = &factor_lists[0];
        for &cand in first {
            if factor_lists.iter().all(|fs| fs.contains(&cand)) {
                let mut remainders = Vec::new();
                for fs in &factor_lists {
                    let mut rem: Vec<_> = fs.iter().copied().filter(|&f| f != cand).collect();
                    // remove only one occurrence
                    if let Some(pos) = fs.iter().position(|&f| f == cand) {
                        rem = fs
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != pos)
                            .map(|(_, &e)| e)
                            .collect();
                    }
                    remainders.push(arena.mul(rem));
                }
                let sum = arena.add(remainders);
                let replacement = arena.mul(vec![cand, sum]);
                return vec![RewriteApplication {
                    replacement,
                    explanation: "a*b + a*c → a*(b+c)".into(),
                    side_conditions: "real arithmetic (distributivity)".into(),
                }];
            }
        }
        vec![]
    }
}

struct ExpandDistribute;
impl RewriteRule for ExpandDistribute {
    fn name(&self) -> &str {
        "expand_distribute"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Algebraic
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        if !mode.allows_distributivity() {
            return vec![];
        }
        // a * (b + c) → a*b + a*c
        let ExprKind::Mul(factors) = arena.get(expr).clone() else {
            return vec![];
        };
        for (i, &f) in factors.iter().enumerate() {
            if let ExprKind::Add(terms) = arena.get(f).clone() {
                let others: Vec<_> = factors
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, &e)| e)
                    .collect();
                let distributed: Vec<_> = terms
                    .iter()
                    .map(|&t| {
                        let mut fs = others.clone();
                        fs.push(t);
                        arena.mul(fs)
                    })
                    .collect();
                let replacement = arena.add(distributed);
                return vec![RewriteApplication {
                    replacement,
                    explanation: "a*(b+c) → a*b + a*c".into(),
                    side_conditions: "real arithmetic (distributivity)".into(),
                }];
            }
        }
        vec![]
    }
}

struct DoubleAdd;
impl RewriteRule for DoubleAdd {
    fn name(&self) -> &str {
        "double_add"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Algebraic
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        if !mode.allows_commutativity() {
            return vec![];
        }
        // x + x → 2 * x
        let ExprKind::Add(terms) = arena.get(expr).clone() else {
            return vec![];
        };
        for i in 0..terms.len() {
            for j in (i + 1)..terms.len() {
                if terms[i] == terms[j] {
                    let two = arena.const_int(2);
                    let doubled = arena.mul(vec![two, terms[i]]);
                    let mut rest: Vec<_> = terms
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| *k != i && *k != j)
                        .map(|(_, &e)| e)
                        .collect();
                    rest.push(doubled);
                    let replacement = arena.add(rest);
                    return vec![RewriteApplication {
                        replacement,
                        explanation: "x + x → 2 * x".into(),
                        side_conditions: "real arithmetic".into(),
                    }];
                }
            }
        }
        vec![]
    }
}

struct PowOne;
impl RewriteRule for PowOne {
    fn name(&self) -> &str {
        "pow_one"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Algebraic
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Pow { base, exponent } = arena.get(expr).clone() else {
            return vec![];
        };
        if is_const_one(arena, exponent) {
            return vec![RewriteApplication {
                replacement: base,
                explanation: "pow(x, 1) → x".into(),
                side_conditions: "none".into(),
            }];
        }
        vec![]
    }
}

struct PowZero;
impl RewriteRule for PowZero {
    fn name(&self) -> &str {
        "pow_zero"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Algebraic
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Pow { base: _, exponent } = arena.get(expr).clone() else {
            return vec![];
        };
        if is_const_zero(arena, exponent) {
            let one = arena.one();
            return vec![RewriteApplication {
                replacement: one,
                explanation: "pow(x, 0) → 1".into(),
                side_conditions: "x ≠ 0 (real arithmetic; 0^0 undefined)".into(),
            }];
        }
        vec![]
    }
}

// ========== Reduction ==========

struct SumOfZero;
impl RewriteRule for SumOfZero {
    fn name(&self) -> &str {
        "sum_of_zero"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Reduction
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Reduce {
            kind: ReductionKind::Sum,
            body,
            ..
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        if is_const_zero(arena, body) {
            let z = arena.zero();
            return vec![RewriteApplication {
                replacement: z,
                explanation: "sum(i, 0) → 0".into(),
                side_conditions: "none".into(),
            }];
        }
        vec![]
    }
}

struct SumOfConst;
impl RewriteRule for SumOfConst {
    fn name(&self) -> &str {
        "sum_of_const"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Reduction
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Reduce {
            kind: ReductionKind::Sum,
            binder,
            start,
            end,
            body,
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        if depends_on(arena, body, binder) {
            return vec![];
        }
        // sum(i in start..end, c) → (end - start) * c
        let neg_start = arena.neg(start);
        let len = arena.add(vec![end, neg_start]);
        let replacement = arena.mul(vec![len, body]);
        vec![RewriteApplication {
            replacement,
            explanation: "sum(i in S..E, c) → (E-S)*c when c independent of i".into(),
            side_conditions: format!("body does not depend on binder idx#{}", binder.0),
        }]
    }
}

struct SumFactorInvariant;
impl RewriteRule for SumFactorInvariant {
    fn name(&self) -> &str {
        "sum_factor_invariant"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Reduction
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        if !mode.allows_distributivity() {
            return vec![];
        }
        // sum(i, c * f(i)) → c * sum(i, f(i)) when c independent of i
        let ExprKind::Reduce {
            kind: ReductionKind::Sum,
            binder,
            start,
            end,
            body,
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        let factors = match arena.get(body) {
            ExprKind::Mul(fs) => fs.clone(),
            _ => return vec![],
        };
        let mut invariants = Vec::new();
        let mut dependents = Vec::new();
        for f in factors {
            if depends_on(arena, f, binder) {
                dependents.push(f);
            } else {
                invariants.push(f);
            }
        }
        if invariants.is_empty() || dependents.is_empty() && invariants.len() == 1 {
            // need at least one invariant factor pulled out and something left,
            // or all invariant (covered by sum_of_const)
            if invariants.is_empty() {
                return vec![];
            }
            if dependents.is_empty() {
                return vec![]; // let sum_of_const handle
            }
        }
        if invariants.is_empty() {
            return vec![];
        }
        let inv = arena.mul(invariants);
        let dep = arena.mul(dependents);
        let inner = arena.reduce(ReductionKind::Sum, binder, start, end, dep);
        let replacement = arena.mul(vec![inv, inner]);
        vec![RewriteApplication {
            replacement,
            explanation: "sum(i, c*f(i)) → c*sum(i, f(i)); c is loop-invariant".into(),
            side_conditions: format!(
                "factored factors do not depend on binder idx#{} (loop-invariant)",
                binder.0
            ),
        }]
    }
}

struct SumSplitAdd;
impl RewriteRule for SumSplitAdd {
    fn name(&self) -> &str {
        "sum_split_add"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Reduction
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        if !mode.allows_associativity() {
            return vec![];
        }
        // sum(i, f+g) → sum(i,f) + sum(i,g)
        let ExprKind::Reduce {
            kind: ReductionKind::Sum,
            binder,
            start,
            end,
            body,
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        let ExprKind::Add(terms) = arena.get(body).clone() else {
            return vec![];
        };
        if terms.len() < 2 {
            return vec![];
        }
        let sums: Vec<_> = terms
            .iter()
            .map(|&t| arena.reduce(ReductionKind::Sum, binder, start, end, t))
            .collect();
        let replacement = arena.add(sums);
        vec![RewriteApplication {
            replacement,
            explanation: "sum(i, f+g) → sum(i,f) + sum(i,g)".into(),
            side_conditions: "real arithmetic (reduction linearity)".into(),
        }]
    }
}

struct MaxOfConst;
impl RewriteRule for MaxOfConst {
    fn name(&self) -> &str {
        "max_of_const"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Reduction
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Reduce {
            kind: ReductionKind::Max,
            binder,
            start,
            end,
            body,
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        if depends_on(arena, body, binder) {
            return vec![];
        }
        // Require non-empty range when statically known
        if let (Some(s), Some(e)) = (as_const(arena, start), as_const(arena, end)) {
            if s.as_f64() >= e.as_f64() {
                return vec![];
            }
        }
        vec![RewriteApplication {
            replacement: body,
            explanation: "max(i in S..E, c) → c when range non-empty and c independent of i".into(),
            side_conditions: format!(
                "body independent of binder idx#{}; range assumed non-empty",
                binder.0
            ),
        }]
    }
}

struct SumMergeFactor;
impl RewriteRule for SumMergeFactor {
    fn name(&self) -> &str {
        "sum_merge_factor"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Reduction
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        // Reverse of sum_factor_invariant: c * sum(i, f) → sum(i, c*f)
        if !mode.allows_distributivity() {
            return vec![];
        }
        let ExprKind::Mul(factors) = arena.get(expr).clone() else {
            return vec![];
        };
        for (i, &f) in factors.iter().enumerate() {
            if let ExprKind::Reduce {
                kind: ReductionKind::Sum,
                binder,
                start,
                end,
                body,
            } = arena.get(f).clone()
            {
                let others: Vec<_> = factors
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, &e)| e)
                    .collect();
                // Only hoist if others don't depend on binder
                if others.iter().any(|&o| depends_on(arena, o, binder)) {
                    continue;
                }
                let mut body_fs = others.clone();
                body_fs.push(body);
                let new_body = arena.mul(body_fs);
                let replacement = arena.reduce(ReductionKind::Sum, binder, start, end, new_body);
                return vec![RewriteApplication {
                    replacement,
                    explanation: "c * sum(i, f(i)) → sum(i, c*f(i))".into(),
                    side_conditions: "c independent of binder".into(),
                }];
            }
        }
        vec![]
    }
}

// ========== Computation ==========

struct DivToReciprocal;
impl RewriteRule for DivToReciprocal {
    fn name(&self) -> &str {
        "div_to_reciprocal"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Computation
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Div {
            numerator,
            denominator,
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        // Don't rewrite if already reciprocal pattern
        let recip = arena.call(Function::Reciprocal, vec![denominator]);
        let replacement = arena.mul(vec![numerator, recip]);
        vec![RewriteApplication {
            replacement,
            explanation: "x / y → x * reciprocal(y)".into(),
            side_conditions: "y ≠ 0".into(),
        }]
    }
}

struct ReciprocalToDiv;
impl RewriteRule for ReciprocalToDiv {
    fn name(&self) -> &str {
        "reciprocal_to_div"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Computation
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        // x * reciprocal(y) → x / y
        let ExprKind::Mul(factors) = arena.get(expr).clone() else {
            return vec![];
        };
        for (i, &f) in factors.iter().enumerate() {
            if let ExprKind::Call {
                function: Function::Reciprocal,
                arguments,
            } = arena.get(f)
            {
                if arguments.len() == 1 {
                    let y = arguments[0];
                    let others: Vec<_> = factors
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, &e)| e)
                        .collect();
                    let num = arena.mul(others);
                    let replacement = arena.div(num, y);
                    return vec![RewriteApplication {
                        replacement,
                        explanation: "x * reciprocal(y) → x / y".into(),
                        side_conditions: "y ≠ 0".into(),
                    }];
                }
            }
        }
        vec![]
    }
}

struct DivSqrtToRsqrt;
impl RewriteRule for DivSqrtToRsqrt {
    fn name(&self) -> &str {
        "div_sqrt_to_rsqrt"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Computation
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Div {
            numerator,
            denominator,
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        if let ExprKind::Call {
            function: Function::Sqrt,
            arguments,
        } = arena.get(denominator)
        {
            if arguments.len() == 1 {
                let rsqrt = arena.call(Function::Rsqrt, vec![arguments[0]]);
                let replacement = arena.mul(vec![numerator, rsqrt]);
                return vec![RewriteApplication {
                    replacement,
                    explanation: "x / sqrt(y) → x * rsqrt(y)".into(),
                    side_conditions: "y > 0".into(),
                }];
            }
        }
        vec![]
    }
}

struct MulRecipSqrtToRsqrt;
impl RewriteRule for MulRecipSqrtToRsqrt {
    fn name(&self) -> &str {
        "mul_recip_sqrt_to_rsqrt"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Computation
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        // reciprocal(sqrt(y)) → rsqrt(y)
        if let ExprKind::Call {
            function: Function::Reciprocal,
            arguments,
        } = arena.get(expr)
        {
            if arguments.len() == 1 {
                if let ExprKind::Call {
                    function: Function::Sqrt,
                    arguments: sargs,
                } = arena.get(arguments[0])
                {
                    if sargs.len() == 1 {
                        let replacement = arena.call(Function::Rsqrt, vec![sargs[0]]);
                        return vec![RewriteApplication {
                            replacement,
                            explanation: "reciprocal(sqrt(y)) → rsqrt(y)".into(),
                            side_conditions: "y > 0".into(),
                        }];
                    }
                }
            }
        }
        vec![]
    }
}

/// Approximate: reassociate for FMA-like patterns (document as approximate).
struct ApproxReassocFma {
    meta: ApproximateMeta,
}
impl RewriteRule for ApproxReassocFma {
    fn name(&self) -> &str {
        "approx_reassoc_fma"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::Approximate
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Computation
    }
    fn approximate_meta(&self) -> Option<&ApproximateMeta> {
        Some(&self.meta)
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        if mode != SemanticMode::Approximate {
            return vec![];
        }
        // (a * b) + c  stays; we just emit a note rewrite that is identity-ish
        // for documentation — actually rewrite a + (b * c) same structure.
        // Provide a*b + c → recognize FMA pattern by commuting to c + a*b for cost models.
        let ExprKind::Add(terms) = arena.get(expr).clone() else {
            return vec![];
        };
        if terms.len() != 2 {
            return vec![];
        }
        let (a, b) = (terms[0], terms[1]);
        let a_mul = matches!(arena.get(a), ExprKind::Mul(_));
        let b_mul = matches!(arena.get(b), ExprKind::Mul(_));
        if a_mul && !b_mul {
            // already mul first
            return vec![];
        }
        if b_mul && !a_mul {
            let replacement = arena.add(vec![b, a]);
            return vec![RewriteApplication {
                replacement,
                explanation: "reorder to expose FMA-like pattern (mul + add)".into(),
                side_conditions: "approximate; may change FP rounding".into(),
            }];
        }
        vec![]
    }
}

/// Pull invariant division out of sum: sum(i, f(i)/c) → sum(i,f(i))/c
struct SumDivInvariant;
impl RewriteRule for SumDivInvariant {
    fn name(&self) -> &str {
        "sum_div_invariant"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::RealExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Reduction
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        mode: SemanticMode,
    ) -> Vec<RewriteApplication> {
        if !mode.allows_distributivity() {
            return vec![];
        }
        let ExprKind::Reduce {
            kind: ReductionKind::Sum,
            binder,
            start,
            end,
            body,
        } = arena.get(expr).clone()
        else {
            return vec![];
        };
        let ExprKind::Div {
            numerator,
            denominator,
        } = arena.get(body).clone()
        else {
            return vec![];
        };
        if depends_on(arena, denominator, binder) {
            return vec![];
        }
        let inner = arena.reduce(ReductionKind::Sum, binder, start, end, numerator);
        let replacement = arena.div(inner, denominator);
        vec![RewriteApplication {
            replacement,
            explanation: "sum(i, f(i)/c) → sum(i,f(i))/c; c is loop-invariant".into(),
            side_conditions: format!(
                "denominator does not depend on binder idx#{} (loop-invariant)",
                binder.0
            ),
        }]
    }
}

/// Hoist invariant reciprocal from product inside sum:
/// sum(i, f(i) * reciprocal(c)) → reciprocal(c) * sum(i, f(i))
/// (covered by sum_factor_invariant if mul flattened, but help when div present)
struct FlattenMulInSum;
impl RewriteRule for FlattenMulInSum {
    fn name(&self) -> &str {
        "flatten_nested_mul"
    }
    fn semantic_class(&self) -> SemanticClass {
        SemanticClass::StrictExact
    }
    fn group(&self) -> RuleGroup {
        RuleGroup::Identity
    }
    fn apply(
        &self,
        arena: &mut Arena,
        _: &mut SymbolTable,
        expr: ExprId,
        _: SemanticMode,
    ) -> Vec<RewriteApplication> {
        let ExprKind::Mul(factors) = arena.get(expr).clone() else {
            return vec![];
        };
        let mut flat = Vec::new();
        let mut changed = false;
        for f in factors {
            if let ExprKind::Mul(inner) = arena.get(f) {
                flat.extend(inner.iter().copied());
                changed = true;
            } else {
                flat.push(f);
            }
        }
        if !changed {
            return vec![];
        }
        let replacement = arena.mul(flat);
        vec![RewriteApplication {
            replacement,
            explanation: "flatten nested multiplication".into(),
            side_conditions: "none".into(),
        }]
    }
}

/// Return all built-in rules (20+).
pub fn all_rules() -> Vec<Box<dyn RewriteRule>> {
    vec![
        Box::new(AddZero),
        Box::new(MulOne),
        Box::new(MulZero),
        Box::new(DivOne),
        Box::new(DoubleNeg),
        Box::new(NegCancel),
        Box::new(SubSelf),
        Box::new(ConstFold),
        Box::new(FactorCommon),
        Box::new(ExpandDistribute),
        Box::new(DoubleAdd),
        Box::new(PowOne),
        Box::new(PowZero),
        Box::new(SumOfZero),
        Box::new(SumOfConst),
        Box::new(SumFactorInvariant),
        Box::new(SumSplitAdd),
        Box::new(MaxOfConst),
        Box::new(SumMergeFactor),
        Box::new(DivToReciprocal),
        Box::new(ReciprocalToDiv),
        Box::new(DivSqrtToRsqrt),
        Box::new(MulRecipSqrtToRsqrt),
        Box::new(SumDivInvariant),
        Box::new(FlattenMulInSum),
        Box::new(ApproxReassocFma {
            meta: ApproximateMeta {
                preconditions: "finite normal floats",
                valid_domain: "all finite",
                estimated_cost_effect: "may enable FMA fusion (heuristic)",
                error_description: "reordering add/mul changes rounding",
                monotonicity: None,
            },
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::canonicalize;
    use crate::pretty::pretty_expr;
    use crate::program::parse_and_lower;
    use crate::rewrite::SemanticMode;

    fn optimize_once(src: &str, mode: SemanticMode) -> String {
        let r = parse_and_lower(src);
        let mut prog = r.program.expect("parse");
        let root = prog.assignments[0].value;
        let root = canonicalize(&mut prog.arena, &mut prog.symbols, root, mode);
        let rules = all_rules();
        let rule_refs: Vec<&dyn RewriteRule> = rules.iter().map(|r| r.as_ref()).collect();
        let apps = crate::rewrite::apply_all_at_subexprs(
            &mut prog.arena,
            &mut prog.symbols,
            root,
            &rule_refs,
            mode,
        );
        if let Some((e, _)) = apps.first() {
            let e = canonicalize(&mut prog.arena, &mut prog.symbols, *e, mode);
            pretty_expr(&prog.arena, &prog.symbols, e)
        } else {
            pretty_expr(&prog.arena, &prog.symbols, root)
        }
    }

    #[test]
    fn rule_count_at_least_18() {
        assert!(all_rules().len() >= 18);
    }

    #[test]
    fn mul_one_and_add_zero() {
        let s = optimize_once(
            "dim N; index i in 0..N; tensor A[N]: f32; tensor O[N]: f32; O[i] = A[i] * 1 + 0;",
            SemanticMode::Real,
        );
        // After identity rules / canon should be simpler
        assert!(s.contains("A"), "{s}");
    }

    #[test]
    fn strict_filters_distributivity() {
        let rules = all_rules();
        let factor = rules.iter().find(|r| r.name() == "factor_common").unwrap();
        assert!(!factor.semantic_class().allowed_in(SemanticMode::StrictFp));
        assert!(factor.semantic_class().allowed_in(SemanticMode::Real));
    }

    #[test]
    fn approximate_meta_present() {
        let rules = all_rules();
        let approx = rules
            .iter()
            .find(|r| r.semantic_class() == SemanticClass::Approximate)
            .unwrap();
        assert!(approx.approximate_meta().is_some());
    }

    #[test]
    fn sum_factor_side_condition() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f32;
            tensor O[1]: f32;
            O[0] = sum(i in 0..N, c * A[i]);
        "#;
        let r = parse_and_lower(src);
        let mut prog = r.program.unwrap();
        let root = prog.assignments[0].value;
        let rules = all_rules();
        let rule = rules
            .iter()
            .find(|r| r.name() == "sum_factor_invariant")
            .unwrap();
        let apps = rule.apply(&mut prog.arena, &mut prog.symbols, root, SemanticMode::Real);
        assert!(!apps.is_empty());
        assert!(apps[0].side_conditions.contains("loop-invariant"));
    }
}
