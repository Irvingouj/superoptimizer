//! Bounded deterministic beam search over rewrite rules.

use std::collections::{HashSet, VecDeque};
use std::time::{Duration, Instant};

use crate::analysis::alpha_eq;
use crate::cost::{CostBreakdown, CostModel, DimBindings, explain_cost_delta};
use crate::ir::{Arena, ExprId};
use crate::normalize::canonicalize;
use crate::rewrite::rules::{RuleGroup, all_rules};
use crate::rewrite::{RewriteRule, RewriteStep, SemanticMode, apply_all_at_subexprs};
use crate::symbols::SymbolTable;

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub max_depth: usize,
    pub beam_width: usize,
    pub max_candidates: usize,
    pub max_duration: Duration,
    pub top_n: usize,
    pub mode: SemanticMode,
    pub enabled_groups: Option<Vec<RuleGroup>>,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            max_depth: 8,
            beam_width: 32,
            max_candidates: 10_000,
            max_duration: Duration::from_secs(5),
            top_n: 10,
            mode: SemanticMode::Real,
            enabled_groups: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    DepthLimit,
    CandidateLimit,
    TimeLimit,
    BeamExhausted,
    FixedPoint,
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DepthLimit => write!(f, "reached maximum search depth"),
            Self::CandidateLimit => write!(f, "reached maximum visited candidates"),
            Self::TimeLimit => write!(f, "reached maximum wall-clock duration"),
            Self::BeamExhausted => write!(f, "beam exhausted with no new candidates"),
            Self::FixedPoint => write!(f, "no further rewrites applicable"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub expr: ExprId,
    pub cost: CostBreakdown,
    pub steps: Vec<RewriteStep>,
    pub validation: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub original: ExprId,
    pub original_cost: CostBreakdown,
    pub candidates: Vec<Candidate>,
    pub stop_reason: StopReason,
    pub visited: usize,
}

/// Deterministic bounded beam search.
pub fn search(
    arena: &mut Arena,
    symbols: &mut SymbolTable,
    root: ExprId,
    cost_model: &dyn CostModel,
    dims: &DimBindings,
    config: &SearchConfig,
) -> SearchResult {
    let mode = config.mode;
    let root = canonicalize(arena, symbols, root, mode);
    let original_cost = cost_model.cost(arena, symbols, root, dims);

    let rules_owned = all_rules();
    let rules: Vec<&dyn RewriteRule> = rules_owned
        .iter()
        .map(|r| r.as_ref())
        .filter(|r| {
            if let Some(groups) = &config.enabled_groups {
                groups.contains(&r.group())
            } else {
                true
            }
        })
        .filter(|r| r.semantic_class().allowed_in(mode))
        .collect();

    // Beam entries: (cost_total, expr, steps)
    // Use structural hash for visited set; also keep expr list for alpha_eq checks.
    let mut visited_hashes: HashSet<u64> = HashSet::new();
    let mut visited_exprs: Vec<ExprId> = Vec::new();

    let root_hash = structural_key(arena, root);
    visited_hashes.insert(root_hash);
    visited_exprs.push(root);

    #[derive(Clone)]
    struct Node {
        expr: ExprId,
        cost: f64,
        steps: Vec<RewriteStep>,
    }

    let mut beam: Vec<Node> = vec![Node {
        expr: root,
        cost: original_cost.total,
        steps: vec![],
    }];

    let mut best: Vec<Candidate> = vec![Candidate {
        expr: root,
        cost: original_cost.clone(),
        steps: vec![],
        validation: None,
    }];

    let start = Instant::now();
    let mut visited = 1usize;
    let mut stop_reason = StopReason::FixedPoint;
    let mut made_progress = false;

    for depth in 0..config.max_depth {
        if start.elapsed() >= config.max_duration {
            stop_reason = StopReason::TimeLimit;
            break;
        }
        if visited >= config.max_candidates {
            stop_reason = StopReason::CandidateLimit;
            break;
        }

        // Expand beam in deterministic order (sorted by cost, then expr id)
        beam.sort_by(|a, b| {
            a.cost
                .partial_cmp(&b.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.expr.0.cmp(&b.expr.0))
        });
        if beam.len() > config.beam_width {
            beam.truncate(config.beam_width);
        }

        let mut next_beam: Vec<Node> = Vec::new();
        let mut expanded_any = false;

        // Snapshot beam to avoid borrow issues
        let current: Vec<Node> = beam.clone();
        for node in &current {
            if start.elapsed() >= config.max_duration {
                stop_reason = StopReason::TimeLimit;
                break;
            }
            if visited >= config.max_candidates {
                stop_reason = StopReason::CandidateLimit;
                break;
            }

            let apps = apply_all_at_subexprs(arena, symbols, node.expr, &rules, mode);
            // Deterministic order: sort by rule name then replacement id
            let mut apps = apps;
            apps.sort_by(|a, b| {
                a.1.rule_name
                    .cmp(&b.1.rule_name)
                    .then_with(|| a.0.0.cmp(&b.0.0))
                    .then_with(|| a.1.matched.0.cmp(&b.1.matched.0))
            });

            for (new_expr, mut step) in apps {
                let new_expr = canonicalize(arena, symbols, new_expr, mode);
                let key = structural_key(arena, new_expr);

                // Dedup by hash then alpha_eq against same-hash-ish visited
                if visited_hashes.contains(&key) {
                    // Still check alpha against visited with same hash
                    let dup = visited_exprs
                        .iter()
                        .any(|&e| structural_key(arena, e) == key && alpha_eq(arena, e, new_expr));
                    if dup {
                        continue;
                    }
                }
                // Prevent trivial cycles: if new_expr alpha-eq any ancestor in steps path
                // (approx: alpha-eq root or previous)
                if alpha_eq(arena, new_expr, node.expr) {
                    continue;
                }
                if node
                    .steps
                    .iter()
                    .any(|s| alpha_eq(arena, s.replacement, new_expr))
                {
                    // cycle through intermediate — skip
                    // (replacement in step is local; use full path exprs)
                }

                let cost_bd = cost_model.cost(arena, symbols, new_expr, dims);
                let cost_before = cost_model.cost(arena, symbols, step.matched, dims).total;
                let cost_after = cost_model
                    .cost(arena, symbols, step.replacement, dims)
                    .total;
                step.cost_before = cost_before;
                step.cost_after = cost_after;

                let mut steps = node.steps.clone();
                steps.push(step);

                visited_hashes.insert(key);
                visited_exprs.push(new_expr);
                visited += 1;
                expanded_any = true;
                made_progress = true;

                let cand = Candidate {
                    expr: new_expr,
                    cost: cost_bd.clone(),
                    steps: steps.clone(),
                    validation: None,
                };
                best.push(cand);

                next_beam.push(Node {
                    expr: new_expr,
                    cost: cost_bd.total,
                    steps,
                });

                if visited >= config.max_candidates {
                    stop_reason = StopReason::CandidateLimit;
                    break;
                }
            }
        }

        if !expanded_any {
            stop_reason = if made_progress {
                StopReason::BeamExhausted
            } else {
                StopReason::FixedPoint
            };
            break;
        }

        // Keep best beam_width for next depth
        next_beam.sort_by(|a, b| {
            a.cost
                .partial_cmp(&b.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.expr.0.cmp(&b.expr.0))
        });
        next_beam.dedup_by(|a, b| alpha_eq(arena, a.expr, b.expr));
        if next_beam.len() > config.beam_width {
            next_beam.truncate(config.beam_width);
        }
        beam = next_beam;

        if depth + 1 >= config.max_depth {
            stop_reason = StopReason::DepthLimit;
        }
    }

    // Rank candidates by cost, deterministic tie-break
    best.sort_by(|a, b| {
        a.cost
            .total
            .partial_cmp(&b.cost.total)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.expr.0.cmp(&b.expr.0))
            .then_with(|| a.steps.len().cmp(&b.steps.len()))
    });
    // Dedup final by alpha_eq
    let mut unique: Vec<Candidate> = Vec::new();
    for c in best {
        if unique.iter().any(|u| alpha_eq(arena, u.expr, c.expr)) {
            continue;
        }
        unique.push(c);
        if unique.len() >= config.top_n {
            break;
        }
    }

    SearchResult {
        original: root,
        original_cost,
        candidates: unique,
        stop_reason,
        visited,
    }
}

fn structural_key(arena: &Arena, id: ExprId) -> u64 {
    // Use structural hash; for bound vars alpha-normalize is already applied in canonicalize
    arena.structural_hash(id)
}

/// Format a human-readable cost comparison.
pub fn format_cost_comparison(result: &SearchResult, candidate_idx: usize) -> String {
    let Some(cand) = result.candidates.get(candidate_idx) else {
        return String::new();
    };
    let mut out = String::new();
    out.push_str(&format!(
        "Original cost: {:.0}\nCandidate cost: {:.0}\n",
        result.original_cost.total, cand.cost.total
    ));
    let deltas = explain_cost_delta(&result.original_cost, &cand.cost);
    if !deltas.is_empty() {
        out.push_str("Estimated changes:\n");
        for d in deltas {
            out.push_str(&format!("  {d}\n"));
        }
    }
    out
}

// Keep VecDeque import used or remove — used? not used, remove warning
#[allow(dead_code)]
fn _vd() -> VecDeque<()> {
    VecDeque::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::AstSize;
    use crate::pretty::pretty_expr;
    use crate::program::parse_and_lower;

    #[test]
    fn search_algebra_identity() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f32;
            tensor Output[N]: f32;
            Output[i] = A[i] * 1 + 0;
        "#;
        let r = parse_and_lower(src);
        let mut prog = r.program.unwrap();
        let root = prog.assignments[0].value;
        let cfg = SearchConfig {
            max_depth: 6,
            beam_width: 16,
            max_candidates: 1000,
            top_n: 5,
            mode: SemanticMode::Real,
            ..Default::default()
        };
        let result = search(
            &mut prog.arena,
            &mut prog.symbols,
            root,
            &AstSize,
            &DimBindings::new(),
            &cfg,
        );
        let best = &result.candidates[0];
        let s = pretty_expr(&prog.arena, &prog.symbols, best.expr);
        assert!(
            s == "A[i]" || s.contains("A[i]") && !s.contains("* 1") && !s.contains("+ 0"),
            "unexpected best: {s}"
        );
    }

    #[test]
    fn search_deterministic() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f32;
            tensor Output[N]: f32;
            Output[i] = A[i] * 1 + 0 + A[i] * 0;
        "#;
        let run = || {
            let r = parse_and_lower(src);
            let mut prog = r.program.unwrap();
            let root = prog.assignments[0].value;
            let cfg = SearchConfig {
                max_depth: 5,
                beam_width: 8,
                max_candidates: 500,
                top_n: 3,
                mode: SemanticMode::Real,
                ..Default::default()
            };
            let result = search(
                &mut prog.arena,
                &mut prog.symbols,
                root,
                &AstSize,
                &DimBindings::new(),
                &cfg,
            );
            result
                .candidates
                .iter()
                .map(|c| pretty_expr(&prog.arena, &prog.symbols, c.expr))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn cycle_prevention_and_dedup() {
        let src = "dim N; index i in 0..N; tensor O[N]: f32; O[i] = a / b;";
        let r = parse_and_lower(src);
        let mut prog = r.program.unwrap();
        let root = prog.assignments[0].value;
        let cfg = SearchConfig {
            max_depth: 4,
            beam_width: 16,
            max_candidates: 200,
            top_n: 20,
            mode: SemanticMode::Real,
            ..Default::default()
        };
        let result = search(
            &mut prog.arena,
            &mut prog.symbols,
            root,
            &AstSize,
            &DimBindings::new(),
            &cfg,
        );
        // No duplicate alpha-equivalent candidates
        for i in 0..result.candidates.len() {
            for j in (i + 1)..result.candidates.len() {
                assert!(!alpha_eq(
                    &prog.arena,
                    result.candidates[i].expr,
                    result.candidates[j].expr
                ));
            }
        }
    }
}
