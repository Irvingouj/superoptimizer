//! Arena-backed intermediate representation for indexed scalar expressions.
//!
//! Expression nodes are interned in an [`Arena`] so rewrites share structure
//! and identity is a stable `ExprId`. Bound indices use `IndexId`, never bare
//! strings, so shadowing is modeled correctly.

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};

use rustc_hash::FxHasher;
use serde::{Deserialize, Serialize};

use crate::symbols::{IndexId, SymbolId, TensorId};

/// Stable handle into an expression arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExprId(pub u32);

/// Stable handle into a predicate arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PredicateId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Number {
    Int(i64),
    Float(f64),
}

impl Number {
    pub fn as_f64(self) -> f64 {
        match self {
            Number::Int(i) => i as f64,
            Number::Float(f) => f,
        }
    }

    pub fn is_zero(self) -> bool {
        match self {
            Number::Int(i) => i == 0,
            Number::Float(f) => f == 0.0,
        }
    }

    pub fn is_one(self) -> bool {
        match self {
            Number::Int(i) => i == 1,
            Number::Float(f) => f == 1.0,
        }
    }

    pub fn is_minus_one(self) -> bool {
        match self {
            Number::Int(i) => i == -1,
            Number::Float(f) => f == -1.0,
        }
    }

    pub fn negate(self) -> Number {
        match self {
            Number::Int(i) => Number::Int(-i),
            Number::Float(f) => Number::Float(-f),
        }
    }

    pub fn add(self, other: Number) -> Number {
        match (self, other) {
            (Number::Int(a), Number::Int(b)) => Number::Int(a.saturating_add(b)),
            (a, b) => Number::Float(a.as_f64() + b.as_f64()),
        }
    }

    pub fn mul(self, other: Number) -> Number {
        match (self, other) {
            (Number::Int(a), Number::Int(b)) => Number::Int(a.saturating_mul(b)),
            (a, b) => Number::Float(a.as_f64() * b.as_f64()),
        }
    }

    pub fn div(self, other: Number) -> Option<Number> {
        let d = other.as_f64();
        if d == 0.0 {
            return None;
        }
        match (self, other) {
            (Number::Int(a), Number::Int(b)) if b != 0 && a % b == 0 => Some(Number::Int(a / b)),
            (a, b) => Some(Number::Float(a.as_f64() / b.as_f64())),
        }
    }

    pub fn pow(self, exp: Number) -> Option<Number> {
        match (self, exp) {
            (Number::Int(b), Number::Int(e)) if (0..=20).contains(&e) => {
                Some(Number::Int(b.saturating_pow(e as u32)))
            }
            (b, e) => {
                let r = b.as_f64().powf(e.as_f64());
                if r.is_finite() {
                    Some(Number::Float(r))
                } else {
                    None
                }
            }
        }
    }
}

impl Eq for Number {}

impl Hash for Number {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Number::Int(i) => {
                0u8.hash(state);
                i.hash(state);
            }
            Number::Float(f) => {
                1u8.hash(state);
                f.to_bits().hash(state);
            }
        }
    }
}

impl fmt::Display for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Number::Int(i) => write!(f, "{i}"),
            Number::Float(v) => {
                if v.fract() == 0.0 && v.abs() < 1e15 {
                    write!(f, "{v:.1}")
                } else {
                    write!(f, "{v}")
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Function {
    Exp,
    Sqrt,
    Rsqrt,
    Reciprocal,
    Abs,
    Min,
    Max,
}

impl Function {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "exp" => Some(Self::Exp),
            "sqrt" => Some(Self::Sqrt),
            "rsqrt" => Some(Self::Rsqrt),
            "reciprocal" => Some(Self::Reciprocal),
            "abs" => Some(Self::Abs),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Reciprocal => "reciprocal",
            Self::Abs => "abs",
            Self::Min => "min",
            Self::Max => "max",
        }
    }

    pub fn arity(self) -> usize {
        match self {
            Self::Min | Self::Max => 2,
            _ => 1,
        }
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionKind {
    Sum,
    Max,
}

impl ReductionKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Max => "max",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExprKind {
    Constant(Number),
    /// Free scalar symbol (not a dimension or index).
    ScalarSymbol(SymbolId),
    /// Reference to a dimension value (e.g. `N` used as a length).
    DimRef(crate::symbols::DimId),
    /// Bound or global index variable.
    IndexRef(IndexId),
    TensorLoad {
        tensor: TensorId,
        indices: Vec<ExprId>,
    },
    Add(Vec<ExprId>),
    Mul(Vec<ExprId>),
    Neg(ExprId),
    Div {
        numerator: ExprId,
        denominator: ExprId,
    },
    Pow {
        base: ExprId,
        exponent: ExprId,
    },
    Call {
        function: Function,
        arguments: Vec<ExprId>,
    },
    Reduce {
        kind: ReductionKind,
        binder: IndexId,
        start: ExprId,
        end: ExprId,
        body: ExprId,
    },
    Select {
        condition: PredicateId,
        then_expr: ExprId,
        else_expr: ExprId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Predicate {
    /// Compare two expressions: left op right.
    Cmp {
        op: CmpOp,
        left: ExprId,
        right: ExprId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

/// Interning arena for expressions and predicates.
#[derive(Debug, Clone, Default)]
pub struct Arena {
    exprs: Vec<ExprKind>,
    predicates: Vec<Predicate>,
    /// Structural hash → first ExprId with that hash (collision-checked).
    expr_index: HashMap<u64, Vec<ExprId>>,
    pred_index: HashMap<u64, Vec<PredicateId>>,
}

impl Arena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn expr_count(&self) -> usize {
        self.exprs.len()
    }

    pub fn get(&self, id: ExprId) -> &ExprKind {
        &self.exprs[id.0 as usize]
    }

    pub fn get_pred(&self, id: PredicateId) -> &Predicate {
        &self.predicates[id.0 as usize]
    }

    fn hash_kind(kind: &ExprKind) -> u64 {
        let mut h = FxHasher::default();
        kind.hash(&mut h);
        h.finish()
    }

    fn hash_pred(p: &Predicate) -> u64 {
        let mut h = FxHasher::default();
        p.hash(&mut h);
        h.finish()
    }

    /// Intern an expression node; returns existing id if structurally equal.
    pub fn intern(&mut self, kind: ExprKind) -> ExprId {
        let h = Self::hash_kind(&kind);
        if let Some(ids) = self.expr_index.get(&h) {
            for &id in ids {
                if self.exprs[id.0 as usize] == kind {
                    return id;
                }
            }
        }
        let id = ExprId(self.exprs.len() as u32);
        self.exprs.push(kind);
        self.expr_index.entry(h).or_default().push(id);
        id
    }

    pub fn intern_pred(&mut self, pred: Predicate) -> PredicateId {
        let h = Self::hash_pred(&pred);
        if let Some(ids) = self.pred_index.get(&h) {
            for &id in ids {
                if self.predicates[id.0 as usize] == pred {
                    return id;
                }
            }
        }
        let id = PredicateId(self.predicates.len() as u32);
        self.predicates.push(pred);
        self.pred_index.entry(h).or_default().push(id);
        id
    }

    pub fn constant(&mut self, n: Number) -> ExprId {
        self.intern(ExprKind::Constant(n))
    }

    pub fn const_int(&mut self, i: i64) -> ExprId {
        self.constant(Number::Int(i))
    }

    pub fn const_float(&mut self, f: f64) -> ExprId {
        self.constant(Number::Float(f))
    }

    pub fn zero(&mut self) -> ExprId {
        self.const_int(0)
    }

    pub fn one(&mut self) -> ExprId {
        self.const_int(1)
    }

    pub fn scalar_symbol(&mut self, id: SymbolId) -> ExprId {
        self.intern(ExprKind::ScalarSymbol(id))
    }

    pub fn dim_ref(&mut self, id: crate::symbols::DimId) -> ExprId {
        self.intern(ExprKind::DimRef(id))
    }

    pub fn index_ref(&mut self, id: IndexId) -> ExprId {
        self.intern(ExprKind::IndexRef(id))
    }

    pub fn tensor_load(&mut self, tensor: TensorId, indices: Vec<ExprId>) -> ExprId {
        self.intern(ExprKind::TensorLoad { tensor, indices })
    }

    pub fn add(&mut self, terms: Vec<ExprId>) -> ExprId {
        match terms.len() {
            0 => self.zero(),
            1 => terms[0],
            _ => self.intern(ExprKind::Add(terms)),
        }
    }

    pub fn mul(&mut self, factors: Vec<ExprId>) -> ExprId {
        match factors.len() {
            0 => self.one(),
            1 => factors[0],
            _ => self.intern(ExprKind::Mul(factors)),
        }
    }

    pub fn neg(&mut self, e: ExprId) -> ExprId {
        self.intern(ExprKind::Neg(e))
    }

    pub fn div(&mut self, numerator: ExprId, denominator: ExprId) -> ExprId {
        self.intern(ExprKind::Div {
            numerator,
            denominator,
        })
    }

    pub fn pow(&mut self, base: ExprId, exponent: ExprId) -> ExprId {
        self.intern(ExprKind::Pow { base, exponent })
    }

    pub fn call(&mut self, function: Function, arguments: Vec<ExprId>) -> ExprId {
        self.intern(ExprKind::Call {
            function,
            arguments,
        })
    }

    pub fn reduce(
        &mut self,
        kind: ReductionKind,
        binder: IndexId,
        start: ExprId,
        end: ExprId,
        body: ExprId,
    ) -> ExprId {
        self.intern(ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        })
    }

    pub fn select(
        &mut self,
        condition: PredicateId,
        then_expr: ExprId,
        else_expr: ExprId,
    ) -> ExprId {
        self.intern(ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        })
    }

    pub fn cmp(&mut self, op: CmpOp, left: ExprId, right: ExprId) -> PredicateId {
        self.intern_pred(Predicate::Cmp { op, left, right })
    }

    /// Structural hash of an expression (stable across runs for same structure).
    pub fn structural_hash(&self, id: ExprId) -> u64 {
        Self::hash_kind(self.get(id))
    }

    /// Deep structural equality (ids may differ if not interned together).
    pub fn structurally_eq(&self, a: ExprId, b: ExprId) -> bool {
        a == b || self.get(a) == self.get(b)
    }

    /// Iterate all expression ids in allocation order.
    pub fn expr_ids(&self) -> impl Iterator<Item = ExprId> + '_ {
        (0..self.exprs.len()).map(|i| ExprId(i as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interning_deduplicates() {
        let mut a = Arena::new();
        let x = a.const_int(1);
        let y = a.const_int(1);
        assert_eq!(x, y);
        let z = a.add(vec![x, y]);
        let w = a.add(vec![x, y]);
        assert_eq!(z, w);
    }

    #[test]
    fn number_ops() {
        assert!(Number::Int(0).is_zero());
        assert!(Number::Int(1).is_one());
        assert_eq!(Number::Int(2).add(Number::Int(3)), Number::Int(5));
    }
}
