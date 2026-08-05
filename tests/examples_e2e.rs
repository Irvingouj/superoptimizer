//! End-to-end tests for the four required demonstration programs.

use std::collections::BTreeMap;
use std::time::Duration;

use scalar_opt::cost::{AstSize, GenericGpu};
use scalar_opt::eval::{DimBindings, EvalContext};
use scalar_opt::pretty::pretty_expr;
use scalar_opt::program::parse_and_lower;
use scalar_opt::rewrite::SemanticMode;
use scalar_opt::search::{SearchConfig, search};
use scalar_opt::serialization::program_to_json;
use scalar_opt::validate::{ValidateConfig, validate_candidate};

fn dims(pairs: &[(&str, u64)]) -> DimBindings {
    pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
}

#[test]
fn basic_algebra_optimizes_to_load() {
    let src = include_str!("../examples/basic_algebra.expr");
    let r = parse_and_lower(src);
    assert!(!r.diagnostics.has_errors(), "{:?}", r.diagnostics.all());
    let mut prog = r.program.unwrap();
    let root = prog.find_assignment("Output").unwrap().value;
    let cfg = SearchConfig {
        max_depth: 6,
        beam_width: 16,
        max_candidates: 1000,
        top_n: 5,
        mode: SemanticMode::Real,
        max_duration: Duration::from_secs(2),
        ..Default::default()
    };
    let result = search(
        &mut prog.arena,
        &mut prog.symbols,
        root,
        &AstSize,
        &BTreeMap::new(),
        &cfg,
    );
    let best = pretty_expr(&prog.arena, &prog.symbols, result.candidates[0].expr);
    assert_eq!(best, "A[i]");
}

#[test]
fn reduction_invariant_extraction() {
    let src = include_str!("../examples/reduction.expr");
    let r = parse_and_lower(src);
    assert!(!r.diagnostics.has_errors(), "{:?}", r.diagnostics.all());
    let mut prog = r.program.unwrap();
    let root = prog.find_assignment("Output").unwrap().value;
    let d = dims(&[("N", 32)]);
    let cfg = SearchConfig {
        max_depth: 10,
        beam_width: 64,
        max_candidates: 20_000,
        top_n: 10,
        mode: SemanticMode::Real,
        max_duration: Duration::from_secs(5),
        ..Default::default()
    };
    let result = search(
        &mut prog.arena,
        &mut prog.symbols,
        root,
        &GenericGpu::default(),
        &d,
        &cfg,
    );
    let best = pretty_expr(&prog.arena, &prog.symbols, result.candidates[0].expr);
    // Expect factoring + rsqrt somewhere in the best or near-best candidates
    let any = result.candidates.iter().any(|c| {
        let s = pretty_expr(&prog.arena, &prog.symbols, c.expr);
        s.contains("rsqrt")
            && s.contains("sum")
            && (s.contains("x + y")
                || s.contains("y + x")
                || s.contains("(x + y)")
                || s.contains("(y + x)"))
            || (s.contains("rsqrt") && s.contains("sum") && s.contains('x') && s.contains('y'))
    });
    assert!(
        any || best.contains("rsqrt") || best.contains("reciprocal"),
        "expected invariant extraction candidate, best={best}"
    );
    assert!(result.candidates[0].cost.total < result.original_cost.total);

    let report = validate_candidate(
        &prog,
        "Output",
        &prog.arena,
        result.candidates[0].expr,
        &d,
        &ValidateConfig {
            samples: 3,
            seed: 7,
            atol: 1e-4,
            rtol: 1e-4,
            mode: SemanticMode::Real,
        },
    )
    .unwrap();
    assert!(report.passed, "{report:?}");
}

#[test]
fn softmax_hoists_denom() {
    let src = include_str!("../examples/softmax_weighted_sum.expr");
    let r = parse_and_lower(src);
    assert!(!r.diagnostics.has_errors(), "{:?}", r.diagnostics.all());
    let mut prog = r.program.unwrap();
    let root = prog.find_assignment("Output").unwrap().value;
    let d = dims(&[("L", 8), ("D", 4)]);
    let cfg = SearchConfig {
        max_depth: 8,
        beam_width: 32,
        max_candidates: 10_000,
        top_n: 10,
        mode: SemanticMode::Real,
        max_duration: Duration::from_secs(5),
        ..Default::default()
    };
    let result = search(
        &mut prog.arena,
        &mut prog.symbols,
        root,
        &GenericGpu::default(),
        &d,
        &cfg,
    );
    let best = pretty_expr(&prog.arena, &prog.symbols, result.candidates[0].expr);
    let hoisted = result.candidates.iter().any(|c| {
        let s = pretty_expr(&prog.arena, &prog.symbols, c.expr);
        (s.contains("reciprocal(Denom[l])") || s.contains("/ Denom[l]"))
            && s.contains("sum")
            && !s.contains("ExpScore") // weak
            || s.contains("reciprocal(Denom")
            || (s.starts_with("sum") && s.contains("/ Denom"))
            || s.contains("reciprocal(Denom[l]) * sum")
            || s.contains("sum") && s.contains("reciprocal(Denom")
    });
    assert!(
        hoisted || best.contains("reciprocal(Denom"),
        "expected denom hoist, best={best}"
    );
    // Explanation path mentions loop-invariant
    let has_invariant_note = result.candidates[0].steps.iter().any(|s| {
        s.side_conditions.contains("loop-invariant") || s.explanation.contains("loop-invariant")
    });
    assert!(has_invariant_note, "missing loop-invariant explanation");
}

#[test]
fn attention_parse_eval_json() {
    let src = include_str!("../examples/attention.expr");
    let r = parse_and_lower(src);
    assert!(!r.diagnostics.has_errors(), "{:?}", r.diagnostics.all());
    let prog = r.program.unwrap();
    assert_eq!(prog.assignments.len(), 3);
    assert_eq!(prog.dependency_order.len(), 3);

    let json = program_to_json(&prog, r.diagnostics.all());
    let s = serde_json::to_string(&json).unwrap();
    assert!(s.contains("format_version"));
    assert!(s.contains("Score"));

    let d = dims(&[("B", 1), ("L", 2), ("D", 3), ("H", 1), ("K", 2)]);
    let mut ctx = EvalContext::new(&prog, &d).unwrap();
    ctx.fill_inputs(123).unwrap();
    ctx.eval_program().unwrap();
    let score = prog.symbols.lookup_tensor("Score").unwrap();
    let data = &ctx.tensors[&score].data_f64;
    assert!(!data.is_empty());
    assert!(data.iter().all(|v| v.is_finite()));
}
