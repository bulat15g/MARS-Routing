# Provenance and reproducibility boundary

[MARS-Routing](https://github.com/bulat15g/MARS-Routing) version `1.0.0` was derived from the
reference snapshot dated 4 November 2026. The export updates repository and
license metadata, removes internal audit and relocation records, replaces
internal references with [SPEC.md](SPEC.md) requirements, and documents
attack sources and explicit external inputs. The public series JSON has its
own integrity digest after metadata cleanup. The export includes the
architecture-facing interfaces and tests. Model weights, real benchmark
datasets and recorded model outputs are separate. See [CITATION.cff](CITATION.cff).

## Implementation lineage

The package includes explicit input-type × model-profile routing, D0–D7
composition, configuration loaders, optional offline classifier tuning,
paired-outcome calculations and model/checkpoint interfaces. The current API
requires explicit tables and thresholds. The named design example is not an
accepted configuration for an arbitrary protected model. Series execution
requires an explicitly loaded series JSON; saved classifier trees have their
own validated schema. Table-versus-constant decisions require explicit holdout
components, fit on their complement and return the frozen selected candidate. `deployment_routing_table(decision, tiers)`
expands that one-model decision into twelve cells using all three explicit tier
labels, repeating the constant route or the four type-specific routes.
`describe_policy_oof` instead returns `bootstrap_lower_quantile`,
`descriptive_refit_table` and `descriptive_refit_constant`; the refit candidates
use all supplied rows and do not authorize deployment. `route_series` and
`run_series` require an explicit model profile. `EXAMPLE_MODEL_TIERS` is an
illustrative exact-ID catalog, not a new empirical profile measurement.

The default D0–D7 profile, `measured`, implements the local Ada-local, Rap-local
and Gaussian-5 procedures of the September series. It preserves that series'
preambles, Gaussian/JPEG transformations and advisory keyword vote. The bundled
`configs/series_2026_09_05.json` preserves the source thresholds, routing table and calibration status.
Public metadata changes result in a recomputed configuration digest. Explicit `faithful` selects the previous adapters;
the selector name does not certify fidelity to published methods. Route names
are retained for traceability, not method-level quality rankings or guarantees.

The CPU, recorded-trace and finite Lean/Python checks below were recorded
against the explicit-configuration reference snapshot. Earlier tests and
mutation results retain their original scope. No test result below was
measured anew on the public export.

## Evidence that is included

- The separately implemented evaluator `tests/semantic_reference.py` and
  synthetic tests are included. It does not import implementation constants,
  adapters or classifiers to compute expected behavior.
- Its finite domains comprise 51,200 phase traces, 196,608 selections and
  87,552 combined cases: 335,360 comparisons, with overlapping domains. The
  response alphabet, inputs and exact compared fields are defined in [SPEC.md](SPEC.md).
- A separate nonconstant-table domain checks 960 distinct selections, including
  48 D2→D4 covering replacements, and 912 distinct execution arguments;
  [SPEC.md](SPEC.md) distinguishes them from indexed comparisons.
- `formal/` contains an executable Lean selection model and 42 kernel-checked
  named results. Its correspondence with Python is a byte comparison on
  884,400 cases, not a refinement proof for arbitrary Python execution.
- `tests/evidence/` contains compact historical test/mutation summaries and
  plans. Large logs, raw model outputs and experimental archives are separate.
  Test filenames `test_wave*` reflect development order and retain their stable
  identifiers so those records remain usable. Mutation plans display paths
  from this repository root. The byte-addressed 425-row CSV preserves its
  recorded paths and digest; the replay script resolves them from this root.
  Pass `--before` with the matching historical sources for byte relocation.

## Recorded checks requiring external artifacts

The archive-assisted CPU run recorded 393 passed, 0 skipped and 1,284 subtests
passed. The standalone installed-wheel check recorded 377 passed, 16 skipped
and 196 subtests passed.
Without archives, 16 skips concern six complete-series-executor tests, four
legacy checks, five aggregation checks and one archive-loader check. These
skips are explicit and are not successful comparisons.

The additional archived-executor comparison used 1,056 finite cases, importing
the unchanged executor and substituting inference only. Backend batches were
flattened into ordered per-image requests. Supply the authorized executor file
through `MARS_SERIES_EXECUTOR` and use its dependency environment.
`MARS_REQUIRE_SERIES_CONFORMANCE=1` makes missing executor code or dependencies
an error. The archive-loader check takes its authorized Python file through
`MARS_ARCHIVE_LOADER` and relocates its routing pointer to this implementation.

Legacy comparisons require `MARS_BEFORE_SRC` (the historical source directory)
and `MARS_COMPAT_INPUTS` (its policy and saved feature/checkpoint inputs).
Aggregation parity takes the authorized Python file through
`MARS_AGGREGATION_SOURCE`. It extracts aggregation via AST without executing
GPU entry points. The separately implemented synthetic reference tests need
only the files in this repository.

A recorded-trace audit matched 896 traces: 96 D0–D7 traces and 800 traces from
the September paired replay, covering 1,641 logical model requests. All 745
Gaussian/JPEG copy pixel hashes matched after regenerating transformations.
Compared fields included ordered texts, explicit generation arguments, image
properties/digests, prompt-template and rendered-prompt digests and final answers.
The response tape was reconstructed from saved final answers and copy candidates.
Selection of the returned response was checked on 149 traces with S. On
747 traces without S, that response was supplied directly by the tape. None
of the 1,641 archived calls contains `response_sha256`; successful new calls
record the SHA-256 of the UTF-8 response. This establishes control-trace equality
conditional on that tape, not renewed
model generation. Judgment status was distinguished from phase-execution status.
Hidden backend defaults, full tokenization, KV/RNG state, batching and throughput
were not checked. The later fresh-data series lacks per-call logs and is outside
this audit; no general ioco inclusion claim follows.

All 20 saved holdout decisions reproduced exactly as constant selections;
400/400 routing choices matched the explicitly loaded series configuration.
Branch coverage on the disclosed set («раскрытый набор») without archives is
644/842 (76.48%), with 198 uncovered, across all 15 implementation modules.
The earlier source had 637/832 (76.56%) with partial archives; the denominator
and external inputs differ, so these are not a controlled coverage delta. The earlier disclosed mutation regression detected
356/425 with 69 survivors. This is a historical snapshot result; four removed
runner methods account for 43 of those original mutation positions. No new
mutation score for the reduced source is asserted. The earlier held-out score was 322/425 (75.76%);
reading the survivors prevents interpreting the newer result as held out.
These are records of their stated checks, not new measurements of model quality.

Substantive Lean results include `best_spec`, `key_lex`, `covering_exact`,
`covering_feasible_minimum`, `covering_infeasible`,
`covering_budget_independent` and `covering_idempotent`; totality and uniqueness
follow from the functional definition. See [formal/README.md](formal/README.md).

## What must be obtained separately

For new inference: licensed model weights and tokenizer/chat templates, a
compatible optional inference stack, benchmark files and images, and an explicitly
selected configuration. For replay or reproduction of historical experiments: the
matching experiment source, exact split/ID lists, raw outputs/checkpoints,
judge contract, aggregation code, environment record and weight revisions.
Similar route names in this package do not establish identical result lineage.

For every new experiment retain source revision and package version, all input
and configuration hashes, model and tokenizer revisions, runtime versions,
seeds, explicit generation parameters, errors and verdict coverage. Available
checkpoint weight-revision metadata does not hash tensor contents and does not
identify changes behind an external service. The demo is routing plumbing only.
