//! Command-line interface for scalar-opt.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};

use crate::analysis::{bound_indices, free_indices};
use crate::cost::{DimBindings, parse_cost_model};
use crate::normalize::canonicalize;
use crate::pretty::{pretty_expr, pretty_program};
use crate::program::parse_and_lower;
use crate::rewrite::SemanticMode;
use crate::search::{SearchConfig, format_cost_comparison, search};
use crate::serialization::{
    JSON_FORMAT_VERSION, OptimizationResultJson, optimization_to_json, program_to_json,
};
use crate::validate::{ValidateConfig, format_report, validate_candidate};

#[derive(Parser, Debug)]
#[command(
    name = "scalar-opt",
    version,
    about = "Prototype symbolic indexed-scalar optimizer for tensor-style expressions"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Parse a program and print IR / diagnostics
    Parse {
        file: PathBuf,
        #[arg(long, default_value = "text")]
        format: OutputFormat,
    },
    /// Canonicalize the target assignment expression
    Normalize {
        file: PathBuf,
        #[arg(long)]
        target: String,
        #[arg(long, default_value = "real")]
        semantics: String,
    },
    /// Bounded rewrite search for lower-cost candidates
    Optimize {
        file: PathBuf,
        #[arg(long)]
        target: String,
        #[arg(long, default_value = "real")]
        semantics: String,
        #[arg(long, default_value = "generic-cpu")]
        cost_model: String,
        #[arg(long = "dim", value_name = "NAME=VAL")]
        dims: Vec<String>,
        #[arg(long, default_value_t = 32)]
        beam_width: usize,
        #[arg(long, default_value_t = 8)]
        max_depth: usize,
        #[arg(long, default_value_t = 10000)]
        max_candidates: usize,
        #[arg(long, default_value_t = 10)]
        top: usize,
        #[arg(long, default_value_t = 5.0)]
        max_seconds: f64,
        #[arg(long)]
        validate: bool,
        #[arg(long, default_value_t = 5)]
        samples: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 1e-5)]
        atol: f64,
        #[arg(long, default_value_t = 1e-5)]
        rtol: f64,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value = "text")]
        format: OutputFormat,
    },
    /// Numerically validate a candidate expression against the original
    Validate {
        file: PathBuf,
        #[arg(long)]
        target: String,
        /// Path to a pretty-printed candidate expression file, or optimization JSON
        #[arg(long)]
        candidate: Option<PathBuf>,
        /// Use candidate index from optimization-result JSON (with --candidate pointing to JSON)
        #[arg(long, default_value_t = 0)]
        candidate_index: usize,
        #[arg(long = "dim", value_name = "NAME=VAL")]
        dims: Vec<String>,
        #[arg(long, default_value_t = 100)]
        samples: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 1e-5)]
        atol: f64,
        #[arg(long, default_value_t = 1e-5)]
        rtol: f64,
        #[arg(long, default_value = "real")]
        semantics: String,
    },
    /// Explain rewrite steps from an optimization result JSON
    Explain {
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        candidate: usize,
    },
}

#[derive(Debug, Clone, ValueEnum)]
pub enum OutputFormat {
    Text,
    Json,
}

pub fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Parse { file, format } => cmd_parse(file, format),
        Commands::Normalize {
            file,
            target,
            semantics,
        } => cmd_normalize(file, target, semantics),
        Commands::Optimize {
            file,
            target,
            semantics,
            cost_model,
            dims,
            beam_width,
            max_depth,
            max_candidates,
            top,
            max_seconds,
            validate,
            samples,
            seed,
            atol,
            rtol,
            output,
            format,
        } => cmd_optimize(OptimizeArgs {
            file,
            target,
            semantics,
            cost_model,
            dims,
            beam_width,
            max_depth,
            max_candidates,
            top,
            max_seconds,
            validate,
            samples,
            seed,
            atol,
            rtol,
            output,
            format,
        }),
        Commands::Validate {
            file,
            target,
            candidate,
            candidate_index,
            dims,
            samples,
            seed,
            atol,
            rtol,
            semantics,
        } => cmd_validate(
            file,
            target,
            candidate,
            candidate_index,
            dims,
            samples,
            seed,
            atol,
            rtol,
            semantics,
        ),
        Commands::Explain { file, candidate } => cmd_explain(file, candidate),
    }
}

fn read_file(path: &PathBuf) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))
}

fn parse_dims(specs: &[String]) -> Result<DimBindings, String> {
    let mut map = BTreeMap::new();
    for s in specs {
        let (k, v) = s
            .split_once('=')
            .ok_or_else(|| format!("invalid --dim '{s}', expected NAME=VAL"))?;
        let val: u64 = v
            .parse()
            .map_err(|_| format!("invalid dim value in '{s}'"))?;
        map.insert(k.to_string(), val);
    }
    Ok(map)
}

fn parse_semantics(s: &str) -> Result<SemanticMode, String> {
    SemanticMode::parse(s)
        .ok_or_else(|| format!("unknown semantics '{s}' (expected strict-fp, real, approximate)"))
}

fn cmd_parse(file: PathBuf, format: OutputFormat) -> Result<(), String> {
    let src = read_file(&file)?;
    let result = parse_and_lower(&src);
    match format {
        OutputFormat::Json => {
            if let Some(prog) = &result.program {
                let j = program_to_json(prog, result.diagnostics.all());
                println!(
                    "{}",
                    serde_json::to_string_pretty(&j).map_err(|e| e.to_string())?
                );
            } else {
                let err = serde_json::json!({
                    "format_version": JSON_FORMAT_VERSION,
                    "error": true,
                    "diagnostics": result.diagnostics.all(),
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&err).map_err(|e| e.to_string())?
                );
                return Err("parse failed".into());
            }
        }
        OutputFormat::Text => {
            for d in result.diagnostics.all() {
                eprintln!("{d}");
            }
            let Some(prog) = result.program else {
                return Err("parse failed".into());
            };
            println!("=== Declarations ===");
            print!("{}", pretty_program(&prog));
            println!("\n=== Assignments (normalized IR pretty) ===");
            for a in &prog.assignments {
                let name = prog.symbols.tensor_name(a.target);
                let idxs: Vec<_> = a
                    .indices
                    .iter()
                    .map(|i| match i {
                        crate::program::AssignIndex::Var(id) => {
                            prog.symbols.index_name(*id).to_string()
                        }
                        crate::program::AssignIndex::Const(c) => c.to_string(),
                    })
                    .collect();
                let free: Vec<_> = free_indices(&prog.arena, a.value)
                    .into_iter()
                    .map(|i| prog.symbols.index_name(i).to_string())
                    .collect();
                let bound: Vec<_> = bound_indices(&prog.arena, a.value)
                    .into_iter()
                    .map(|i| format!("{}#{}", prog.symbols.index_name(i), i.0))
                    .collect();
                println!(
                    "{name}[{}] = {};",
                    idxs.join(", "),
                    pretty_expr(&prog.arena, &prog.symbols, a.value)
                );
                println!("  free indices: {free:?}");
                println!("  bound indices: {bound:?}");
            }
            println!("\n=== Dependency order ===");
            for &i in &prog.dependency_order {
                println!("  {}", prog.symbols.tensor_name(prog.assignments[i].target));
            }
            if !result.diagnostics.is_empty() {
                println!("\n=== Diagnostics ===");
                for d in result.diagnostics.all() {
                    println!("{d}");
                }
            }
        }
    }
    Ok(())
}

fn cmd_normalize(file: PathBuf, target: String, semantics: String) -> Result<(), String> {
    let mode = parse_semantics(&semantics)?;
    let src = read_file(&file)?;
    let result = parse_and_lower(&src);
    for d in result.diagnostics.all() {
        eprintln!("{d}");
    }
    let mut prog = result.program.ok_or("parse failed")?;
    let assign = prog
        .find_assignment(&target)
        .ok_or_else(|| format!("target '{target}' not found"))?
        .clone();
    let norm = canonicalize(&mut prog.arena, &mut prog.symbols, assign.value, mode);
    println!(
        "{}[{}] = {};",
        target,
        assign
            .indices
            .iter()
            .map(|i| match i {
                crate::program::AssignIndex::Var(id) => prog.symbols.index_name(*id).to_string(),
                crate::program::AssignIndex::Const(c) => c.to_string(),
            })
            .collect::<Vec<_>>()
            .join(", "),
        pretty_expr(&prog.arena, &prog.symbols, norm)
    );
    Ok(())
}

struct OptimizeArgs {
    file: PathBuf,
    target: String,
    semantics: String,
    cost_model: String,
    dims: Vec<String>,
    beam_width: usize,
    max_depth: usize,
    max_candidates: usize,
    top: usize,
    max_seconds: f64,
    validate: bool,
    samples: usize,
    seed: u64,
    atol: f64,
    rtol: f64,
    output: Option<PathBuf>,
    format: OutputFormat,
}

fn cmd_optimize(args: OptimizeArgs) -> Result<(), String> {
    let mode = parse_semantics(&args.semantics)?;
    let cost = parse_cost_model(&args.cost_model)
        .ok_or_else(|| format!("unknown cost model '{}'", args.cost_model))?;
    let dims = parse_dims(&args.dims)?;
    let src = read_file(&args.file)?;
    let result = parse_and_lower(&src);
    for d in result.diagnostics.all() {
        eprintln!("{d}");
    }
    let mut prog = result.program.ok_or("parse failed")?;
    let assign = prog
        .find_assignment(&args.target)
        .ok_or_else(|| format!("target '{}' not found", args.target))?
        .clone();

    let cfg = SearchConfig {
        max_depth: args.max_depth,
        beam_width: args.beam_width,
        max_candidates: args.max_candidates,
        max_duration: Duration::from_secs_f64(args.max_seconds),
        top_n: args.top,
        mode,
        enabled_groups: None,
    };

    let search_result = search(
        &mut prog.arena,
        &mut prog.symbols,
        assign.value,
        cost.as_ref(),
        &dims,
        &cfg,
    );

    let mut validations = Vec::new();
    if args.validate {
        let vcfg = ValidateConfig {
            samples: args.samples,
            seed: args.seed,
            atol: args.atol,
            rtol: args.rtol,
            mode,
        };
        for cand in &search_result.candidates {
            match validate_candidate(&prog, &args.target, &prog.arena, cand.expr, &dims, &vcfg) {
                Ok(r) => validations.push(Some(r)),
                Err(e) => {
                    eprintln!("validation error: {e}");
                    validations.push(None);
                }
            }
        }
    } else {
        validations = vec![None; search_result.candidates.len()];
    }

    let json = optimization_to_json(
        &prog,
        &args.target,
        &args.semantics,
        &args.cost_model,
        &search_result,
        &validations,
    );

    if let Some(path) = &args.output {
        let s = serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?;
        fs::write(path, s).map_err(|e| format!("write {}: {e}", path.display()))?;
    }

    match args.format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?
            );
        }
        OutputFormat::Text => {
            println!("=== Optimize: {} ===", args.target);
            println!("semantics: {}", mode);
            println!("cost model: {} (heuristic, not real hardware)", cost.name());
            println!(
                "original: {}",
                pretty_expr(&prog.arena, &prog.symbols, search_result.original)
            );
            println!("original cost: {:.2}", search_result.original_cost.total);
            println!("stop reason: {}", search_result.stop_reason);
            println!("visited candidates: {}", search_result.visited);
            println!();
            for (i, cand) in search_result.candidates.iter().enumerate() {
                println!("--- candidate {i} ---");
                println!(
                    "expr: {}",
                    pretty_expr(&prog.arena, &prog.symbols, cand.expr)
                );
                println!("cost: {:.2}", cand.cost.total);
                print!("{}", format_cost_comparison(&search_result, i));
                if !cand.steps.is_empty() {
                    println!("rewrite steps:");
                    for (si, step) in cand.steps.iter().enumerate() {
                        println!(
                            "  {}. {} [{}]: {}",
                            si + 1,
                            step.rule_name,
                            step.semantic_class,
                            step.explanation
                        );
                        if step.side_conditions.contains("loop-invariant") {
                            println!(
                                "     note: expression is loop-invariant w.r.t. reduction binder"
                            );
                        }
                        println!("     cost {:.2} → {:.2}", step.cost_before, step.cost_after);
                    }
                }
                if let Some(Some(v)) = validations.get(i) {
                    println!("{}", format_report(v));
                }
                println!();
            }
        }
    }
    Ok(())
}

fn cmd_validate(
    file: PathBuf,
    target: String,
    candidate: Option<PathBuf>,
    candidate_index: usize,
    dims: Vec<String>,
    samples: usize,
    seed: u64,
    atol: f64,
    rtol: f64,
    semantics: String,
) -> Result<(), String> {
    let mode = parse_semantics(&semantics)?;
    let dims = parse_dims(&dims)?;
    let src = read_file(&file)?;
    let result = parse_and_lower(&src);
    let prog = result.program.ok_or("parse failed")?;
    let assign = prog
        .find_assignment(&target)
        .ok_or_else(|| format!("target '{target}' not found"))?;

    // If candidate is an optimization JSON or expression file, compare against it;
    // if missing, validate original against itself.
    if let Some(path) = candidate {
        let text = read_file(&path)?;
        let expr_text = if text.trim_start().starts_with('{') {
            let opt: OptimizationResultJson =
                serde_json::from_str(&text).map_err(|e| format!("invalid JSON: {e}"))?;
            let cand = opt
                .candidates
                .get(candidate_index)
                .ok_or("candidate index out of range")?;
            cand.pretty.clone()
        } else {
            text.trim().to_string()
        };
        let mini = wrap_expr_as_program(&prog, &target, &expr_text)?;
        let r2 = parse_and_lower(&mini);
        let p2 = r2
            .program
            .ok_or_else(|| format!("failed to reparse candidate: {:?}", r2.diagnostics.all()))?;
        return validate_with_program(&prog, &p2, &target, &dims, samples, seed, atol, rtol, mode);
    }

    let report = validate_candidate(
        &prog,
        &target,
        &prog.arena,
        assign.value,
        &dims,
        &ValidateConfig {
            samples,
            seed,
            atol,
            rtol,
            mode,
        },
    )?;
    print!("{}", format_report(&report));
    if report.passed {
        Ok(())
    } else {
        Err("validation failed".into())
    }
}

fn validate_with_program(
    original: &crate::program::Program,
    candidate_prog: &crate::program::Program,
    target: &str,
    dims: &DimBindings,
    samples: usize,
    seed: u64,
    atol: f64,
    rtol: f64,
    mode: SemanticMode,
) -> Result<(), String> {
    let cand = candidate_prog
        .find_assignment(target)
        .ok_or("candidate missing target")?;
    let report = validate_candidate(
        original,
        target,
        &candidate_prog.arena,
        cand.value,
        dims,
        &ValidateConfig {
            samples,
            seed,
            atol,
            rtol,
            mode,
        },
    )?;
    print!("{}", format_report(&report));
    if report.passed {
        Ok(())
    } else {
        Err("validation failed".into())
    }
}

/// Build a program source that reuses declarations from `prog` but replaces the target body.
fn wrap_expr_as_program(
    prog: &crate::program::Program,
    target: &str,
    expr_text: &str,
) -> Result<String, String> {
    let mut out = String::new();
    for d in prog.symbols.dims() {
        out.push_str(&format!("dim {};\n", d.name));
    }
    for gi in &prog.global_indices {
        let name = prog.symbols.index_name(gi.index);
        let s = pretty_expr(&prog.arena, &prog.symbols, gi.start);
        let e = pretty_expr(&prog.arena, &prog.symbols, gi.end);
        out.push_str(&format!("index {name} in {s}..{e};\n"));
    }
    for t in prog.symbols.tensors() {
        let shape: Vec<_> = t
            .shape
            .iter()
            .map(|axis| match axis {
                crate::symbols::Axis::Dim(d) => prog.symbols.dim_name(*d).to_string(),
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
    let assign = prog
        .find_assignment(target)
        .ok_or_else(|| format!("target {target}"))?;
    let idxs: Vec<_> = assign
        .indices
        .iter()
        .map(|i| match i {
            crate::program::AssignIndex::Var(id) => prog.symbols.index_name(*id).to_string(),
            crate::program::AssignIndex::Const(c) => c.to_string(),
        })
        .collect();
    // Include other assignments for deps
    for a in &prog.assignments {
        let tname = prog.symbols.tensor_name(a.target);
        if tname == target {
            continue;
        }
        let i2: Vec<_> = a
            .indices
            .iter()
            .map(|i| match i {
                crate::program::AssignIndex::Var(id) => prog.symbols.index_name(*id).to_string(),
                crate::program::AssignIndex::Const(c) => c.to_string(),
            })
            .collect();
        let val = pretty_expr(&prog.arena, &prog.symbols, a.value);
        out.push_str(&format!("{tname}[{}] = {val};\n", i2.join(", ")));
    }
    out.push_str(&format!(
        "{target}[{}] = {};\n",
        idxs.join(", "),
        expr_text.trim().trim_end_matches(';')
    ));
    Ok(out)
}

fn cmd_explain(file: PathBuf, candidate: usize) -> Result<(), String> {
    let text = read_file(&file)?;
    let opt: OptimizationResultJson =
        serde_json::from_str(&text).map_err(|e| format!("invalid optimization JSON: {e}"))?;
    let cand = opt
        .candidates
        .get(candidate)
        .ok_or("candidate index out of range")?;
    println!("=== Explain candidate {candidate} ===");
    println!("original: {}", opt.original.pretty);
    println!("candidate: {}", cand.pretty);
    println!(
        "cost: {:.2} → {:.2}",
        opt.original.cost_total, cand.cost_total
    );
    println!();
    if cand.rewrite_steps.is_empty() {
        println!("(no rewrite steps — original expression)");
        return Ok(());
    }
    for (i, step) in cand.rewrite_steps.iter().enumerate() {
        println!("Step {}:", i + 1);
        println!("  rule: {}", step.rule_name);
        println!("  semantic class: {}", step.semantic_class);
        println!("  matched: {}", step.matched_pretty);
        println!("  replacement: {}", step.replacement_pretty);
        println!("  side conditions: {}", step.side_conditions);
        println!("  explanation: {}", step.explanation);
        println!(
            "  cost before: {:.2}  cost after: {:.2}",
            step.cost_before, step.cost_after
        );
        println!();
    }
    Ok(())
}
