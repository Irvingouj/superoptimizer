//! Versioned JSON serialization for programs and optimization results.

use serde::{Deserialize, Serialize};

use crate::analysis::{bound_indices, free_indices};
use crate::diagnostics::Diagnostic;
use crate::ir::{Arena, ExprId, ExprKind, Function, Number, Predicate, ReductionKind};
use crate::pretty::pretty_expr;
use crate::program::Program;
use crate::rewrite::RewriteStep;
use crate::search::{Candidate, SearchResult, StopReason};
use crate::symbols::SymbolTable;
use crate::validate::ValidationReport;

pub const JSON_FORMAT_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
pub struct ProgramJson {
    pub format_version: u32,
    pub dimensions: Vec<DimJson>,
    pub indices: Vec<IndexJson>,
    pub tensors: Vec<TensorJson>,
    pub scalar_symbols: Vec<SymbolJson>,
    pub assignments: Vec<AssignmentJson>,
    pub dependency_order: Vec<String>,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct DimJson {
    pub name: String,
    pub id: u32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct IndexJson {
    pub name: String,
    pub id: u32,
    pub is_global: bool,
    pub start: Option<String>,
    pub end: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TensorJson {
    pub name: String,
    pub id: u32,
    pub shape: Vec<String>,
    pub dtype: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SymbolJson {
    pub name: String,
    pub id: u32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AssignmentJson {
    pub target: String,
    pub indices: Vec<String>,
    pub value_pretty: String,
    pub value_ir: ExprJson,
    pub free_indices: Vec<String>,
    pub bound_indices: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExprJson {
    Constant {
        value: String,
    },
    ScalarSymbol {
        name: String,
        id: u32,
    },
    DimRef {
        name: String,
        id: u32,
    },
    IndexRef {
        name: String,
        id: u32,
    },
    TensorLoad {
        tensor: String,
        indices: Vec<ExprJson>,
    },
    Add {
        terms: Vec<ExprJson>,
    },
    Mul {
        factors: Vec<ExprJson>,
    },
    Neg {
        expr: Box<ExprJson>,
    },
    Div {
        numerator: Box<ExprJson>,
        denominator: Box<ExprJson>,
    },
    Pow {
        base: Box<ExprJson>,
        exponent: Box<ExprJson>,
    },
    Call {
        function: String,
        arguments: Vec<ExprJson>,
    },
    Reduce {
        reduction: String,
        binder: String,
        binder_id: u32,
        start: Box<ExprJson>,
        end: Box<ExprJson>,
        body: Box<ExprJson>,
    },
    Select {
        op: String,
        left: Box<ExprJson>,
        right: Box<ExprJson>,
        then_expr: Box<ExprJson>,
        else_expr: Box<ExprJson>,
    },
}

pub fn expr_to_json(arena: &Arena, symbols: &SymbolTable, id: ExprId) -> ExprJson {
    match arena.get(id) {
        ExprKind::Constant(n) => ExprJson::Constant {
            value: n.to_string(),
        },
        ExprKind::ScalarSymbol(s) => ExprJson::ScalarSymbol {
            name: symbols.symbol_name(*s).to_string(),
            id: s.0,
        },
        ExprKind::DimRef(d) => ExprJson::DimRef {
            name: symbols.dim_name(*d).to_string(),
            id: d.0,
        },
        ExprKind::IndexRef(i) => ExprJson::IndexRef {
            name: symbols.index_name(*i).to_string(),
            id: i.0,
        },
        ExprKind::TensorLoad { tensor, indices } => ExprJson::TensorLoad {
            tensor: symbols.tensor_name(*tensor).to_string(),
            indices: indices
                .iter()
                .map(|&i| expr_to_json(arena, symbols, i))
                .collect(),
        },
        ExprKind::Add(terms) => ExprJson::Add {
            terms: terms
                .iter()
                .map(|&t| expr_to_json(arena, symbols, t))
                .collect(),
        },
        ExprKind::Mul(factors) => ExprJson::Mul {
            factors: factors
                .iter()
                .map(|&f| expr_to_json(arena, symbols, f))
                .collect(),
        },
        ExprKind::Neg(e) => ExprJson::Neg {
            expr: Box::new(expr_to_json(arena, symbols, *e)),
        },
        ExprKind::Div {
            numerator,
            denominator,
        } => ExprJson::Div {
            numerator: Box::new(expr_to_json(arena, symbols, *numerator)),
            denominator: Box::new(expr_to_json(arena, symbols, *denominator)),
        },
        ExprKind::Pow { base, exponent } => ExprJson::Pow {
            base: Box::new(expr_to_json(arena, symbols, *base)),
            exponent: Box::new(expr_to_json(arena, symbols, *exponent)),
        },
        ExprKind::Call {
            function,
            arguments,
        } => ExprJson::Call {
            function: function.name().to_string(),
            arguments: arguments
                .iter()
                .map(|&a| expr_to_json(arena, symbols, a))
                .collect(),
        },
        ExprKind::Reduce {
            kind,
            binder,
            start,
            end,
            body,
        } => ExprJson::Reduce {
            reduction: kind.name().to_string(),
            binder: symbols.index_name(*binder).to_string(),
            binder_id: binder.0,
            start: Box::new(expr_to_json(arena, symbols, *start)),
            end: Box::new(expr_to_json(arena, symbols, *end)),
            body: Box::new(expr_to_json(arena, symbols, *body)),
        },
        ExprKind::Select {
            condition,
            then_expr,
            else_expr,
        } => match arena.get_pred(*condition) {
            Predicate::Cmp { op, left, right } => ExprJson::Select {
                op: op.as_str().to_string(),
                left: Box::new(expr_to_json(arena, symbols, *left)),
                right: Box::new(expr_to_json(arena, symbols, *right)),
                then_expr: Box::new(expr_to_json(arena, symbols, *then_expr)),
                else_expr: Box::new(expr_to_json(arena, symbols, *else_expr)),
            },
        },
    }
}

pub fn program_to_json(program: &Program, diagnostics: &[Diagnostic]) -> ProgramJson {
    let dimensions = program
        .symbols
        .dims()
        .iter()
        .map(|d| DimJson {
            name: d.name.clone(),
            id: d.id.0,
        })
        .collect();

    let mut indices = Vec::new();
    for info in program.symbols.indices() {
        let (start, end) = program
            .global_indices
            .iter()
            .find(|g| g.index == info.id)
            .map(|g| {
                (
                    Some(pretty_expr(&program.arena, &program.symbols, g.start)),
                    Some(pretty_expr(&program.arena, &program.symbols, g.end)),
                )
            })
            .unwrap_or((None, None));
        indices.push(IndexJson {
            name: info.name.clone(),
            id: info.id.0,
            is_global: info.is_global,
            start,
            end,
        });
    }

    let tensors = program
        .symbols
        .tensors()
        .iter()
        .map(|t| TensorJson {
            name: t.name.clone(),
            id: t.id.0,
            shape: t
                .shape
                .iter()
                .map(|axis| match axis {
                    crate::symbols::Axis::Dim(d) => program.symbols.dim_name(*d).to_string(),
                    crate::symbols::Axis::Const(n) => n.to_string(),
                })
                .collect(),
            dtype: t.dtype.to_string(),
        })
        .collect();

    let scalar_symbols = program
        .symbols
        .symbols()
        .iter()
        .map(|s| SymbolJson {
            name: s.name.clone(),
            id: s.id.0,
        })
        .collect();

    let assignments = program
        .assignments
        .iter()
        .map(|a| {
            let free: Vec<_> = free_indices(&program.arena, a.value)
                .into_iter()
                .map(|i| program.symbols.index_name(i).to_string())
                .collect();
            let bound: Vec<_> = bound_indices(&program.arena, a.value)
                .into_iter()
                .map(|i| format!("{}#{}", program.symbols.index_name(i), i.0))
                .collect();
            AssignmentJson {
                target: program.symbols.tensor_name(a.target).to_string(),
                indices: a
                    .indices
                    .iter()
                    .map(|i| match i {
                        crate::program::AssignIndex::Var(id) => {
                            program.symbols.index_name(*id).to_string()
                        }
                        crate::program::AssignIndex::Const(c) => c.to_string(),
                    })
                    .collect(),
                value_pretty: pretty_expr(&program.arena, &program.symbols, a.value),
                value_ir: expr_to_json(&program.arena, &program.symbols, a.value),
                free_indices: free,
                bound_indices: bound,
            }
        })
        .collect();

    let dependency_order = program
        .dependency_order
        .iter()
        .map(|&i| {
            program
                .symbols
                .tensor_name(program.assignments[i].target)
                .to_string()
        })
        .collect();

    ProgramJson {
        format_version: JSON_FORMAT_VERSION,
        dimensions,
        indices,
        tensors,
        scalar_symbols,
        assignments,
        dependency_order,
        diagnostics: diagnostics.to_vec(),
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct OptimizationResultJson {
    pub format_version: u32,
    pub target: String,
    pub semantics: String,
    pub cost_model: String,
    pub original: ExprResultJson,
    pub candidates: Vec<CandidateJson>,
    pub stop_reason: String,
    pub visited: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ExprResultJson {
    pub pretty: String,
    pub ir: ExprJson,
    pub cost_total: f64,
    pub cost_breakdown: std::collections::BTreeMap<String, f64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CandidateJson {
    pub pretty: String,
    pub ir: ExprJson,
    pub cost_total: f64,
    pub cost_breakdown: std::collections::BTreeMap<String, f64>,
    pub rewrite_steps: Vec<RewriteStepJson>,
    pub validation: Option<ValidationReport>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RewriteStepJson {
    pub rule_name: String,
    pub matched_pretty: String,
    pub replacement_pretty: String,
    pub side_conditions: String,
    pub semantic_class: String,
    pub explanation: String,
    pub cost_before: f64,
    pub cost_after: f64,
}

pub fn optimization_to_json(
    program: &Program,
    target: &str,
    semantics: &str,
    cost_model: &str,
    result: &SearchResult,
    validations: &[Option<ValidationReport>],
) -> OptimizationResultJson {
    let original = ExprResultJson {
        pretty: pretty_expr(&program.arena, &program.symbols, result.original),
        ir: expr_to_json(&program.arena, &program.symbols, result.original),
        cost_total: result.original_cost.total,
        cost_breakdown: result.original_cost.components.clone(),
    };
    let candidates = result
        .candidates
        .iter()
        .enumerate()
        .map(|(i, c)| candidate_to_json(program, c, validations.get(i).and_then(|v| v.clone())))
        .collect();
    OptimizationResultJson {
        format_version: JSON_FORMAT_VERSION,
        target: target.to_string(),
        semantics: semantics.to_string(),
        cost_model: cost_model.to_string(),
        original,
        candidates,
        stop_reason: result.stop_reason.to_string(),
        visited: result.visited,
    }
}

fn candidate_to_json(
    program: &Program,
    c: &Candidate,
    validation: Option<ValidationReport>,
) -> CandidateJson {
    CandidateJson {
        pretty: pretty_expr(&program.arena, &program.symbols, c.expr),
        ir: expr_to_json(&program.arena, &program.symbols, c.expr),
        cost_total: c.cost.total,
        cost_breakdown: c.cost.components.clone(),
        rewrite_steps: c.steps.iter().map(|s| step_to_json(program, s)).collect(),
        validation,
    }
}

fn step_to_json(program: &Program, s: &RewriteStep) -> RewriteStepJson {
    RewriteStepJson {
        rule_name: s.rule_name.clone(),
        matched_pretty: pretty_expr(&program.arena, &program.symbols, s.matched),
        replacement_pretty: pretty_expr(&program.arena, &program.symbols, s.replacement),
        side_conditions: s.side_conditions.clone(),
        semantic_class: s.semantic_class.clone(),
        explanation: s.explanation.clone(),
        cost_before: s.cost_before,
        cost_after: s.cost_after,
    }
}

impl StopReason {
    // already has Display
}

// silence unused imports
#[allow(dead_code)]
fn _u(_f: Function, _n: Number, _r: ReductionKind) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::parse_and_lower;

    #[test]
    fn json_round_trip_structure() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f32;
            tensor O[N]: f32;
            O[i] = A[i] + 1;
        "#;
        let r = parse_and_lower(src);
        let prog = r.program.unwrap();
        let j = program_to_json(&prog, r.diagnostics.all());
        let s = serde_json::to_string(&j).unwrap();
        let back: ProgramJson = serde_json::from_str(&s).unwrap();
        assert_eq!(back.format_version, JSON_FORMAT_VERSION);
        assert_eq!(back.assignments.len(), 1);
        assert_eq!(back.dimensions[0].name, "N");
    }
}
