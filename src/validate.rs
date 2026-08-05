//! Numeric validation of optimized candidates against the original expression.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::eval::{DimBindings, EvalContext, eval_assignment_expr};
use crate::ir::{Arena, ExprId};
use crate::program::Program;
use crate::rewrite::SemanticMode;
use crate::types::ScalarType;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationReport {
    pub samples: usize,
    pub max_abs_error: f64,
    pub max_rel_error: f64,
    pub mean_abs_error: f64,
    pub passed: bool,
    pub first_failing: Option<FailingElement>,
    pub mode: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailingElement {
    pub index: usize,
    pub original: f64,
    pub candidate: f64,
    pub abs_error: f64,
    pub rel_error: f64,
}

#[derive(Debug, Clone)]
pub struct ValidateConfig {
    pub samples: usize,
    pub seed: u64,
    pub atol: f64,
    pub rtol: f64,
    pub mode: SemanticMode,
}

impl Default for ValidateConfig {
    fn default() -> Self {
        Self {
            samples: 10,
            seed: 42,
            atol: 1e-5,
            rtol: 1e-5,
            mode: SemanticMode::Real,
        }
    }
}

/// Compare original assignment expression vs candidate expression numerically.
pub fn validate_candidate(
    program: &Program,
    target_name: &str,
    candidate_arena: &Arena,
    candidate_expr: ExprId,
    dims: &DimBindings,
    cfg: &ValidateConfig,
) -> Result<ValidationReport, String> {
    let assign = program
        .find_assignment(target_name)
        .ok_or_else(|| format!("unknown target assignment: {target_name}"))?;

    let shape: Vec<usize> = program
        .symbols
        .tensor_info(assign.target)
        .shape
        .iter()
        .map(|axis| match axis {
            crate::symbols::Axis::Dim(d) => {
                let name = program.symbols.dim_name(*d);
                *dims.get(name).unwrap_or(&1) as usize
            }
            crate::symbols::Axis::Const(n) => *n as usize,
        })
        .collect();

    let dtype = program.dtype_of(assign.target);
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut count = 0usize;
    let mut first_failing = None;
    let mut passed = true;

    // For strict-fp with exact claims, use tighter comparison
    let (atol, rtol, note) = match cfg.mode {
        SemanticMode::StrictFp => (
            0.0,
            0.0,
            "strict-fp: bitwise/exact comparison where contract claims exactness".to_string(),
        ),
        SemanticMode::Real => (
            cfg.atol,
            cfg.rtol,
            "real: absolute/relative tolerance comparison".to_string(),
        ),
        SemanticMode::Approximate => (
            cfg.atol,
            cfg.rtol,
            "approximate: user tolerances; result may intentionally differ".to_string(),
        ),
    };

    for sample in 0..cfg.samples {
        let seed = cfg.seed.wrapping_add(sample as u64);
        let mut ctx = EvalContext::new(program, dims).map_err(|e| e.to_string())?;
        // Retry input generation on domain errors
        let mut ok = false;
        for retry in 0..8 {
            ctx = EvalContext::new(program, dims).map_err(|e| e.to_string())?;
            ctx.fill_inputs(seed.wrapping_add(retry * 1000))
                .map_err(|e| e.to_string())?;
            // Evaluate upstream assignments first (dependencies)
            if let Err(e) = eval_deps_before(&mut ctx, program, assign.target) {
                let _ = e;
                continue;
            }
            ok = true;
            break;
        }
        if !ok {
            return Err("failed to generate valid inputs after retries".into());
        }

        let orig_vals = eval_assignment_expr(
            &mut ctx,
            &program.arena,
            &assign.indices,
            &shape,
            assign.value,
        )
        .map_err(|e| e.to_string())?;

        let cand_vals = eval_assignment_expr(
            &mut ctx,
            candidate_arena,
            &assign.indices,
            &shape,
            candidate_expr,
        )
        .map_err(|e| e.to_string())?;

        if orig_vals.len() != cand_vals.len() {
            return Err("shape mismatch between original and candidate".into());
        }

        for (i, (&o, &c)) in orig_vals.iter().zip(cand_vals.iter()).enumerate() {
            let (o, c) = match dtype {
                ScalarType::F32 => (o as f32 as f64, c as f32 as f64),
                ScalarType::F64 => (o, c),
            };
            let abs_e = (o - c).abs();
            let rel_e = if o.abs() > 1e-30 {
                abs_e / o.abs()
            } else {
                abs_e
            };
            max_abs = max_abs.max(abs_e);
            max_rel = max_rel.max(rel_e);
            sum_abs += abs_e;
            count += 1;

            let ok_elem = match cfg.mode {
                SemanticMode::StrictFp => {
                    // Bitwise for f32/f64 via to_bits after cast
                    match dtype {
                        ScalarType::F32 => (o as f32).to_bits() == (c as f32).to_bits(),
                        ScalarType::F64 => o.to_bits() == c.to_bits(),
                    }
                }
                _ => abs_e <= atol + rtol * o.abs(),
            };
            if !ok_elem && first_failing.is_none() {
                first_failing = Some(FailingElement {
                    index: i,
                    original: o,
                    candidate: c,
                    abs_error: abs_e,
                    rel_error: rel_e,
                });
                passed = false;
            }
        }
    }

    Ok(ValidationReport {
        samples: cfg.samples,
        max_abs_error: max_abs,
        max_rel_error: max_rel,
        mean_abs_error: if count > 0 {
            sum_abs / count as f64
        } else {
            0.0
        },
        passed,
        first_failing,
        mode: cfg.mode.as_str().to_string(),
        note,
    })
}

fn eval_deps_before(
    ctx: &mut EvalContext<'_>,
    program: &Program,
    target: crate::symbols::TensorId,
) -> Result<(), crate::eval::EvalError> {
    // Evaluate all assignments that `target` depends on (and their deps), but not target itself
    let target_pos = program.assignments.iter().position(|a| a.target == target);
    for &ai in &program.dependency_order {
        if Some(ai) == target_pos {
            continue;
        }
        // Only evaluate if it appears before target in dep order or is a dependency
        // Simpler: evaluate all except target
        if program.assignments[ai].target == target {
            continue;
        }
        // Use internal eval by running full program except skip target — reimplement lightly
    }
    // Evaluate full program assignments except the target (compute deps)
    for &ai in &program.dependency_order {
        if program.assignments[ai].target == target {
            continue;
        }
        eval_one(ctx, ai)?;
    }
    Ok(())
}

fn eval_one(ctx: &mut EvalContext<'_>, ai: usize) -> Result<(), crate::eval::EvalError> {
    // Duplicate of EvalContext::eval_assignment logic via public path:
    // We call eval_program partially by temporarily... just use eval_assignment_expr and write back
    let assign = &ctx.program.assignments[ai];
    let shape = ctx.tensors.get(&assign.target).unwrap().shape.clone();
    let vals = eval_assignment_expr(
        ctx,
        &ctx.program.arena,
        &assign.indices,
        &shape,
        assign.value,
    )?;
    let data = ctx.tensors.get_mut(&assign.target).unwrap();
    for (i, v) in vals.into_iter().enumerate() {
        data.data_f64[i] = match data.dtype {
            ScalarType::F32 => v as f32 as f64,
            ScalarType::F64 => v,
        };
    }
    Ok(())
}

pub fn format_report(r: &ValidationReport) -> String {
    let mut s = String::new();
    s.push_str(&format!("samples: {}\n", r.samples));
    s.push_str(&format!("max_abs_error: {:.6e}\n", r.max_abs_error));
    s.push_str(&format!("max_rel_error: {:.6e}\n", r.max_rel_error));
    s.push_str(&format!("mean_abs_error: {:.6e}\n", r.mean_abs_error));
    s.push_str(&format!(
        "validation: {}\n",
        if r.passed { "PASS" } else { "FAIL" }
    ));
    s.push_str(&format!("mode: {} ({})\n", r.mode, r.note));
    if let Some(f) = &r.first_failing {
        s.push_str(&format!(
            "first_failing: index={} original={} candidate={} abs={} rel={}\n",
            f.index, f.original, f.candidate, f.abs_error, f.rel_error
        ));
    }
    s
}

// silence
#[allow(dead_code)]
fn _bm() -> BTreeMap<String, u64> {
    BTreeMap::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::parse_and_lower;

    #[test]
    fn validate_identity() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f32;
            tensor Output[N]: f32;
            Output[i] = A[i] * 2;
        "#;
        let r = parse_and_lower(src);
        let prog = r.program.unwrap();
        let expr = prog.assignments[0].value;
        let mut dims = DimBindings::new();
        dims.insert("N".into(), 8);
        let report = validate_candidate(
            &prog,
            "Output",
            &prog.arena,
            expr,
            &dims,
            &ValidateConfig {
                samples: 3,
                seed: 1,
                atol: 1e-5,
                rtol: 1e-5,
                mode: SemanticMode::Real,
            },
        )
        .unwrap();
        assert!(report.passed, "{report:?}");
    }
}
