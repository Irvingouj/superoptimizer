# scalar-opt

Prototype **symbolic indexed-scalar optimizer** for tensor-style mathematical
expressions. It accepts a small DSL, lowers to an arena-backed IR, validates
dimensions and ranks, searches rewrite candidates under three semantic modes,
ranks them with heuristic cost models, and can numerically validate results.

This is **not** a general CAS, a full tensor compiler, or a CUDA/LLVM backend.
See [Non-goals](#non-goals).

## Build

```bash
cargo build --release
```

Binary: `target/release/scalar-opt`

## Architecture

```
DSL source
    ↓ lexer / parser (diagnostics with line:column)
    ↓ typed indexed-scalar IR (interned arena)
    ↓ program validation (ranks, deps, duplicates)
    ↓ deterministic canonicalization
    ↓ bounded beam-search rewrites
    ↓ cost ranking (ast-size | generic-cpu | generic-gpu)
    ↓ optional numeric validation
    ↓ pretty-print + rewrite trace (+ JSON)
```

Modules live under `src/` (`lexer`, `parser`, `ir`, `program`, `analysis`,
`normalize`, `rewrite/`, `search`, `cost`, `eval`, `validate`, `cli`, …).
Design details: [`docs/design.md`](docs/design.md).

### Binding model

Bound indices are stable `IndexId`s, not bare strings. Nested `sum(i, sum(i, …))`
uses distinct binders. Free/bound analysis, alpha-equivalence, and
capture-avoiding substitution are implemented on the IR.

### Semantic modes

| Mode | Behavior |
|------|----------|
| `strict-fp` | No reassociation / distributivity. Restricted FP contract: finite normals; no NaN/Inf guarantees; no signed-zero/subnormal claims. |
| `real` | Real-number algebra: commutativity, associativity, distributivity, reduction linearity, invariant extraction. |
| `approximate` | May change results intentionally; approximate rules carry metadata. |

### Cost models

**Heuristic only — not real hardware performance.**

- `ast-size` — unit cost per node  
- `generic-cpu` — weighted ops (div, sqrt, loads, reductions, …)  
- `generic-gpu` — heavier tax on div/nonlinear/loads/invariant recompute  

## DSL syntax (subset)

```text
dim D;
index i in 0..D;
tensor X[D]: f32;
tensor W[D, D]: f64;
tensor Output[1]: f32;          # constant extent allowed

Y[i] = expression;
Output[0] = sum(i in 0..N, A[i] * x);

# expressions: constants, symbols, tensor[idx…], + - * / ^, unary -,
# calls (exp sqrt rsqrt reciprocal abs min max),
# sum(i in s..e, body), max(i in s..e, body),
# select(cond, then, else)
```

Malformed input reports diagnostics with line and column.

## CLI

### Parse

```bash
cargo run --release -- parse examples/attention.expr
cargo run --release -- parse examples/attention.expr --format json
```

Prints declarations, assignments, free/bound indices, dependency order.
JSON uses `format_version: 1`.

### Normalize

```bash
cargo run --release -- normalize examples/basic_algebra.expr \
  --target Output --semantics real
```

### Optimize

```bash
cargo run --release -- optimize examples/softmax_weighted_sum.expr \
  --target Output \
  --semantics real \
  --cost-model generic-gpu \
  --dim L=128 \
  --dim D=64 \
  --beam-width 64 \
  --max-depth 8 \
  --max-candidates 10000 \
  --top 10
```

Useful flags: `--validate --samples N --seed S --atol --rtol --output result.json`.

### Validate

```bash
cargo run --release -- validate examples/reduction.expr \
  --target Output \
  --dim N=32 \
  --samples 100 \
  --seed 42 \
  --atol 1e-5 \
  --rtol 1e-5
```

With a candidate from optimize JSON:

```bash
cargo run --release -- optimize examples/reduction.expr \
  --target Output --semantics real --cost-model generic-gpu --dim N=32 \
  --output /tmp/opt.json --top 3

cargo run --release -- validate examples/reduction.expr \
  --target Output --candidate /tmp/opt.json --candidate-index 0 \
  --dim N=32 --samples 20
```

### Explain

```bash
cargo run --release -- explain /tmp/opt.json --candidate 0
```

## Demonstrations

### 1. Basic algebra

```bash
cargo run --release -- optimize examples/basic_algebra.expr \
  --target Output --semantics real --cost-model ast-size --dim N=32
```

Expected: `Output[i] = A[i]` (via canonicalization / identity rules).

### 2. Reduction invariant extraction

```bash
cargo run --release -- optimize examples/reduction.expr \
  --target Output --semantics real --cost-model generic-gpu \
  --dim N=128 --beam-width 64 --max-depth 10 --top 3 --validate --samples 5
```

Representative best candidate:

```text
rsqrt(k) * (y + x) * sum(_i0 in 0..N, A[_i0])
```

(equivalent to `(x + y) * rsqrt(k) * sum(i, A[i])`)

### 3. Stable softmax weighted sum

```bash
cargo run --release -- optimize examples/softmax_weighted_sum.expr \
  --target Output --semantics real --cost-model generic-gpu \
  --dim L=16 --dim D=8 --beam-width 64 --max-depth 8 --top 5
```

Representative best candidate:

```text
reciprocal(Denom[l]) * sum(_i0 in 0..L, V[_i0, r] * ExpScore[l, _i0])
```

Rewrite steps note that `Denom[l]` is **loop-invariant** w.r.t. the reduction binder.

### 4. Attention score

```bash
cargo run --release -- parse examples/attention.expr
cargo run --release -- parse examples/attention.expr --format json
cargo run --release -- optimize examples/attention.expr \
  --target Score --semantics real --cost-model generic-cpu \
  --dim B=1 --dim L=2 --dim D=4 --dim H=1 --dim K=4 \
  --validate --samples 5
```

## Tests

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets --all-features
```

## Non-goals

Not implemented (and out of scope for this prototype):

- CUDA / Triton / LLVM / SIMD code generation  
- Real GPU benchmarking  
- PyTorch / ONNX / full Transformer import  
- Automatic differentiation  
- Formal SMT / full IEEE-754 proofs  
- Full e-graph equality saturation  
- General Mathematica-style CAS  
- Distributed execution, GUI, LLM API integration  

JSON IR is structured so a future LLM tool could consume traces, but no LLM
client is included.

## Limitations

- Search is incomplete by design (beam bounds); optimality is not guaranteed.  
- Cost models are crude heuristics; do not treat rankings as hardware truth.  
- Strict-fp does not model full IEEE-754 (NaN, signed zero, subnormals).  
- `select` conditions are a small comparison fragment only.  
- Candidate re-parse for `validate --candidate` goes through pretty-print text.  
- No multi-assignment joint optimization (each `--target` is optimized alone).  
- Integer tensor extents (`tensor O[1]`) are supported; mixed symbolic proofs of
  range non-emptiness are only partially static.

## License

MIT
