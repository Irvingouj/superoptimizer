//! scalar-opt: prototype symbolic indexed-scalar optimizer.
//!
//! Pipeline: DSL → lexer/parser → typed IR → canonicalize → rewrite search
//! → cost ranking → numeric validation → pretty print + rewrite trace.

// Prototype-scale pattern matching in rewrite rules is clearer as nested `if`.
#![allow(clippy::collapsible_if)]
// Numeric helpers on `Number` intentionally mirror arithmetic ops without implementing traits.
#![allow(clippy::should_implement_trait)]
// CLI handlers take many explicit options rather than a mega-struct for each subcommand.
#![allow(clippy::too_many_arguments)]

pub mod analysis;
pub mod cli;
pub mod cost;
pub mod diagnostics;
pub mod eval;
pub mod ir;
pub mod lexer;
pub mod normalize;
pub mod parser;
pub mod pretty;
pub mod program;
pub mod rewrite;
pub mod search;
pub mod serialization;
pub mod symbols;
pub mod syntax;
pub mod types;
pub mod validate;

pub use diagnostics::{Diagnostic, Severity, SourceLocation};
pub use ir::{Arena, ExprId, ExprKind, Function, Number, Predicate, PredicateId, ReductionKind};
pub use program::{ParseResult, Program};
pub use search::{SearchConfig, SearchResult, StopReason};
pub use types::ScalarType;
