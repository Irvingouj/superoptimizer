//! Concrete syntax tree produced by the parser (pre-IR).

use crate::diagnostics::SourceLocation;
use crate::types::ScalarType;

#[derive(Debug, Clone)]
pub struct SourceFile {
    pub items: Vec<Item>,
}

#[derive(Debug, Clone)]
pub enum Item {
    Dim(DimDecl),
    Index(IndexDecl),
    Tensor(TensorDecl),
    Assignment(Assignment),
}

#[derive(Debug, Clone)]
pub struct DimDecl {
    pub name: String,
    pub location: SourceLocation,
}

#[derive(Debug, Clone)]
pub struct IndexDecl {
    pub name: String,
    pub start: Expr,
    pub end: Expr,
    pub location: SourceLocation,
}

#[derive(Debug, Clone)]
pub struct TensorDecl {
    pub name: String,
    /// Shape entries are either symbolic dim names or positive integer constants.
    pub shape: Vec<ShapeDim>,
    pub dtype: ScalarType,
    pub location: SourceLocation,
}

#[derive(Debug, Clone)]
pub enum ShapeDim {
    Named(String),
    Const(u64),
}

#[derive(Debug, Clone)]
pub struct Assignment {
    pub target: String,
    /// LHS indices: named index vars or integer constants (e.g. `Output[0]`).
    pub indices: Vec<AssignIndex>,
    pub value: Expr,
    pub location: SourceLocation,
}

#[derive(Debug, Clone)]
pub enum AssignIndex {
    Name(String),
    Const(i64),
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub location: SourceLocation,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Ident(String),
    TensorLoad {
        name: String,
        indices: Vec<Expr>,
    },
    UnaryNeg(Box<Expr>),
    BinOp {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Call {
        name: String,
        args: Vec<Expr>,
    },
    Reduce {
        kind: ReduceKind,
        binder: String,
        start: Box<Expr>,
        end: Box<Expr>,
        body: Box<Expr>,
    },
    Select {
        condition: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    /// Comparison operators used only inside select conditions.
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceKind {
    Sum,
    Max,
}

impl Expr {
    pub fn int(v: i64, location: SourceLocation) -> Self {
        Self {
            kind: ExprKind::Int(v),
            location,
        }
    }

    pub fn float(v: f64, location: SourceLocation) -> Self {
        Self {
            kind: ExprKind::Float(v),
            location,
        }
    }

    pub fn ident(name: impl Into<String>, location: SourceLocation) -> Self {
        Self {
            kind: ExprKind::Ident(name.into()),
            location,
        }
    }
}
