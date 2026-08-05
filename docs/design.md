# scalar-opt design notes

## Expression identity

Expressions live in an interned arena (`Arena`). Each node is an `ExprKind`
stored once; clients hold stable `ExprId` handles. Interning uses structural
hashing (`FxHasher`) with equality collision checks, so:

- structurally identical nodes share one id;
- equality and hashing of ids are O(1) after construction;
- rewrites rebuild only the spine that changes.

## Binding and shadowing

Index binders are `IndexId` values allocated by the symbol table, never bare
strings inside the IR. Nested reductions that reuse a source name (e.g. two
`sum(i in …)`) receive distinct ids. Lexical scope during lowering is a stack
of frames; free/bound analysis and capture-avoiding substitution operate on
ids. Alpha-equivalence compares binders by binding depth, not by name.
Canonicalization optionally alpha-normalizes binders to `_i0`, `_i1`, … for
stable pretty-printing and search deduplication.

## Canonicalization

`normalize::canonicalize` is mode-sensitive:

| Transform                         | strict-fp | real / approximate |
|-----------------------------------|-----------|--------------------|
| Flatten nested Add/Mul            | yes       | yes                |
| Sort commutative operands         | no        | yes                |
| Fold constant-only subtrees       | yes       | yes                |
| Normalize double negation         | yes       | yes                |
| Alpha-normalize binders           | yes       | yes                |

Strict-fp preserves source operand order so reassociation is not introduced
by the normalizer itself.

## Rewrite safety

Each rule declares a `SemanticClass`:

- **strict-exact** — intended to preserve results under the restricted FP
  contract (finite normals; no NaN/Inf; no signed-zero or subnormal claims).
- **real-exact** — exact over mathematical reals; may change FP rounding via
  reassociation / distributivity / reduction linearity.
- **approximate** — may intentionally change results; carries metadata
  (preconditions, domain, cost effect, error description).

Rules are filtered by the active `SemanticMode` before search. Side conditions
(e.g. “factor independent of binder”) are checked with free-variable analysis,
not by pattern matching alone. Dangerous identities such as `x/x → 1` are not
implemented without an explicit non-zero precondition representation.

## Search limits

Search is **bounded beam search**, not an e-graph:

- `max_depth`, `beam_width`, `max_candidates`, wall-clock `max_duration`, `top_n`
- deterministic expansion order (rule name, then expression id)
- structural-hash + alpha-equivalence deduplication
- trivial cycle skip when a rewrite yields an alpha-equal expression
- stop reason reported (`DepthLimit`, `CandidateLimit`, `TimeLimit`, …)

Provenance is a list of `RewriteStep` records (rule, match, replacement,
side conditions, semantic class, local cost before/after).

## Cost models

`ast-size`, `generic-cpu`, and `generic-gpu` are **heuristics**. They are not
measurements of real hardware. GPU-oriented weights heavily tax division,
nonlinear ops, tensor loads, and loop-invariant recomputation inside
reductions. Concrete `--dim NAME=VAL` bindings are required for reduction
iteration estimates.

## Evaluator contract

The interpreter evaluates dense row-major tensors in assignment dependency
order. Inputs are seeded, finite, and biased to positive values to reduce
domain errors for `sqrt` / division. Validation compares original vs candidate
pointwise with mode-dependent tolerances (bitwise for strict-fp exactness
claims; atol/rtol for real and approximate).
