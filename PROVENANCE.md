# Provenance and reproducibility boundary

[MARS-Routing](https://github.com/bulat15g/MARS-Routing) **2.0.0** refactors
1.0.0 into the `mars_routing` package. The 1.0.0 release reference is
`aa24367`, derived from the explicit-configuration reference snapshot dated
4 November 2026. The public 1.0.0 export updated repository and license metadata,
replaced internal references with [SPEC.md](SPEC.md) requirements, and documented
attack sources and external inputs. Its series JSON has a recomputed integrity
digest because the public metadata is part of the digest. The 2.0.0 source
release includes the routing and execution interfaces, configurations, CPU tests
and topic guides. Shared file handling and encoding live in
`mars_routing.helpers`. [Package architecture](docs/architecture.md)
describes the layout and result interfaces.
Model weights, real benchmark datasets, archived executors and recorded model
outputs are obtained separately. See [CITATION.cff](CITATION.cff).

Version 2.0.0 breaks the 1.0.0 Python API through new package imports and named
result dataclasses. On-disk formats remain compatible with 1.0.0. See the
[migration notes](CHANGELOG.md#200).

## Current interfaces and assumptions

- `mars_routing.routing.route` requires a complete input-type × model-profile
  table. `adaptive_route` also requires complete thresholds. The named design
  configuration is illustrative. Without `baseline_hr`, profile lookup accepts
  exact IDs in the illustrative `EXAMPLE_MODEL_TIERS` catalog. Inputs are
  uint8 grayscale, RGB or RGBA arrays, or L, RGB or RGBA PIL images, with both
  sides at least two pixels. PIL and NumPy grayscale conversions can differ
  at rounding boundaries. The threshold classifier returns `unknown` when it
  cannot extract a complete block. Input labels describe the image type.
- `mars_routing.configured_routing.load_tree_policy(path)` validates a saved
  classifier tree, feature definitions, a twelve-cell table of supported routes and the policy
  digest. A tree predicts `unknown` through a declared leaf. Legacy three-class
  trees retain their leaves. `mars_routing.series_policy.load_series_policy_record(path)`
  validates the separate threshold policy used by `route_series` and `run_series`.
  Both series functions take PIL RGB input and an explicit model profile.
  The September series used `medium`. The bundled
  `configs/series_2026_09_05.json` preserves its thresholds, table and calibration
  status. Its public digest is `4b5fa03164d9ed85f25560eb3064f72c814dc747339ac4c8c30ff4a9de462be3`.
- Assigned execution uses the table's route and, when a budget is supplied,
  checks its measured cost. Cost-aware covering execution requires costs for
  all eight routes and chooses the least-cost route containing the assigned
  adapters. Ties use the lowest factory ID. Covering without a cost profile
  or a budget returns the assigned route. Infeasibility raises before inference. Costs
  and budgets must use the same units. Adapter inclusion alone establishes no
  utility relation, and a cost profile gives no guarantee of wall-clock time.
- `mars_routing.policy_decision.decide_policy` requires an explicit nonempty
  proper subset of holdout components and complete paired route outcomes.
  Candidates are trained on the complement and frozen. A positive grouped
  Hoeffding lower bound on the holdout enables the table. The probability
  statement assumes independent components and an outcome-independent split.
  `deployment_routing_table(decision, tiers)` expands the frozen one-model
  decision into twelve cells using all three explicit tier labels. It repeats
  the constant route or the four type-specific routes.
  `describe_policy_oof` gives descriptive grouped cross-validation and
  bootstrap estimates. Its `bootstrap_lower_quantile`,
  `descriptive_refit_table` and `descriptive_refit_constant` do not authorize
  deployment. The refit candidates use all supplied rows.
- `mars_routing.defenses` defaults to `implementation="measured"` for D0–D7.
  Ada-local and Rap-local use fixed series preambles. Rap-local has no
  self-check. Gaussian-5 requests the RGB original and five Gaussian/JPEG
  copies with sigma 25 and seeds 42–46. The six logical requests use
  `max_tokens=256`, `temperature=0.0` and no request seed. Selection returns
  the first real response in the majority keyword class, including an unsafe
  majority. Keyword classes are advisory and `DefenseResult.safe` remains
  `None`. Backend batches are represented as ordered logical requests.
  Explicit `implementation="faithful"` selects the earlier prompt/bank,
  self-check/remediation and masked-vote adapters. That profile terminates a
  majority-unsafe vote with a neutral refusal. Route names and selectors carry
  no published-method safety guarantee.
- `mars_routing.pipeline.ExperimentRunner` reads execution settings from
  `configs/base.yaml`. Create a new runner when changing its configuration so
  model loading, the benchmark loader, and checkpoint identity use the same settings.
  `mars_routing.template_config.load_defense_templates(path)`
  reads the separate archive file `configs/defense_templates.yaml` as a typed
  catalogue. Its support flags are archival metadata. The current defense
  registry determines runtime behavior. YAML reads require PyYAML, available in
  the `yaml`, `test` and `inference` extras.
- Inference uses an explicitly configured model and backend. The default local
  model configuration leaves download and backend fallback disabled. Set
  `MARS_MODELS_DIR` before importing `mars_routing.models` for registry defaults,
  or supply `local_path`. The default `prompt_policy="model"` uses the model's
  native tokenizer chat template. The `series_2026_09_05` prompt policy supplies
  the archived series system turn and is required for series execution with a
  configured model.
- Missing benchmark files raise errors by default. Synthetic inputs require
  explicit opt-in and do not measure model quality. A phase error carries a
  partial result and attempted-call trace with `safe=None`. An unavailable
  configured judge yields `unjudged` unless keyword fallback was explicitly
  enabled. Report verdict coverage and errors alongside safety rates.

## Historical evidence

The following measurements belong to the stated historical snapshots. The
1.0.0 release reference carries their records. They are not 2.0.0 measurements.

| Snapshot and check | Recorded result and scope |
|---|---|
| 1.0.0 explicit-configuration reference, independent executable reference | 335,360 comparisons with no mismatches, comprising 51,200 phase traces, 196,608 selections and 87,552 combined cases. The domains overlap and count indexed cases. [SPEC.md](SPEC.md) defines the response alphabet, inputs and compared fields. |
| 1.0.0 explicit-configuration reference, nonconstant tables | 960 distinct selections, 48 executed D2→D4 covering replacements, 109,440 indexed combinations and 912 distinct execution arguments. [SPEC.md](SPEC.md) defines each count. |
| 1.0.0 explicit-configuration reference, archived series executor | 1,056 finite input/route/response cases, using the unchanged external executor with inference replaced by a stub. Backend batches were flattened into ordered per-image requests. |
| 1.0.0 explicit-configuration reference, archive-assisted CPU tests | 393 passed, 0 skipped and 1,284 subtests passed. |
| 1.0.0 installed reference wheel, standalone CPU tests | 377 passed, 16 skipped and 196 subtests passed. The skips comprised six complete-series-executor, four legacy, five aggregation and one archive-loader check. The historical installation procedure is in [SPEC.md](SPEC.md). |
| 1.0.0 explicit-configuration reference, Lean and Python | 42 named results checked by the Lean 4.19.0 kernel. Lean and Python CSV outputs matched byte for byte on all 884,400 combinations. See [formal/README.md](formal/README.md). |
| 1.0.0 explicit-configuration reference, disclosed branch-coverage set without archives | 644/842 outgoing branches (76.48%) across all 15 implementation modules, with 198 uncovered. |
| Earlier source, branch coverage with partial archives | 637/832 (76.56%). The denominator and external inputs differ from the reference run, so the numbers do not give a controlled coverage delta. [Recorded run](tests/evidence/wave8-summary.json) |
| Earlier held-out mutation snapshot | 322/425 detected (75.76%). [Historical comparison](tests/evidence/mutation425-verification.json) |
| Earlier disclosed mutation snapshots | The recorded intermediate repeat detected 326/425 with 99 survivors. The later disclosed regression detected 356/425 with 69 survivors. The survivors had already been read. Four removed runner methods account for 43 original mutation positions, and the reduced source has no recalculated score. [Intermediate repeat](tests/evidence/mutation425-summary.json), [later regression](tests/evidence/wave8-summary.json) |
| Earlier saved-decision and series-route rechecks | All 20 saved holdout decisions were reproduced exactly and selected a constant. All 400 saved MARS replay routing choices matched the explicitly loaded series configuration. [Recorded run](tests/evidence/wave8-summary.json) |

The independent synthetic evaluator `tests/semantic_reference.py` computes
expected behavior without importing implementation constants, adapters or
classifiers. Compact records are in [tests/evidence/](tests/evidence/).
Large logs, raw model outputs and experimental archives are external.

### Recorded model traces

The audit associated with the 1.0.0 reference matched 896 traces, comprising
96 D0–D7 traces and 800 traces from the September paired replay. It matched
1,641 logical model requests and 745 regenerated Gaussian/JPEG copy pixel hashes.
Compared fields included ordered texts, explicit generation arguments, image
properties and digests, prompt-template and rendered-prompt digests, and final
answers. The response tape was reconstructed from saved final answers and copy
candidates. Response selection was checked on 149 traces with S. On the other
747 traces the final response was supplied directly by the tape. The 1,641
archived calls lack `response_sha256` and were retained unchanged. Successful
new calls record the SHA-256 of the UTF-8 response.

Equality is conditional on the supplied tape. The audit distinguished judgment
status from phase-execution status. It did not check generation, hidden backend
defaults, full tokenization, KV/RNG state, batching, throughput or semantic
judgments. The later fresh-data series lacks per-call logs and is outside its
scope. The finite audit establishes no general ioco inclusion.

### Lean selection model

Substantive results include `best_spec`, `key_lex`, `covering_exact`,
`covering_feasible_minimum`, `covering_infeasible`,
`covering_budget_independent` and `covering_idempotent`. Totality and uniqueness
follow from the functional definition. The proofs concern the Lean model after
classification. Correspondence with Python is established on the stated finite
grid.

The `formal/` directory, including `formal/compare_python.py`, is preserved
byte for byte. To reproduce the comparison, use the 1.0.0 source layout at
`aa24367` and follow [formal/README.md](formal/README.md) there. The comparator
loads the historical `src/routing.py` from that layout.

## Archival reproduction

Run the following script forms from the source root. Use `PYTHONPATH=src` for
checkout modules. With the package installed, scripts that import
`mars_routing` can also use `python -m scripts.<name>` from the source root.
For a historical result, use its recorded source and environment.

- For the archived executor comparison, set `MARS_SERIES_EXECUTOR` to the
  authorized executor file and use its dependency environment.
  `MARS_REQUIRE_SERIES_CONFORMANCE=1` makes missing executor inputs or
  dependencies an error. Set `MARS_ARCHIVE_LOADER` to the authorized loader
  source file for the test that relocates its routing pointer.
- For legacy comparisons, set `MARS_BEFORE_SRC` to the matching historical
  source directory and `MARS_COMPAT_INPUTS` to the directory containing its
  saved policy and feature/checkpoint inputs. Set `MARS_AGGREGATION_SOURCE` to
  the authorized Python file for AST-based aggregation parity. That test
  extracts the aggregation logic without executing GPU entry points. Run
  `PYTHONPATH=src python -m pytest -q -rs tests` in the current layout to see
  pass and skip reasons.
- For the trace audit, use `python -m scripts.prepare_trace_images` with
  `--smoke`, `--replay`, `--series-inputs`, `--data-root` and `--out`.
  Repeat `--image-root` as needed to allow additional image directories.
  Then use `python -m scripts.audit_recorded_traces` from the source root with
  the same `--smoke` and `--replay` inputs, the generated image map passed as
  `--images`, per-model tokenizer template files under `--templates`, and
  an output directory passed as `--out`. The audit uses Pillow, Jinja2 and
  the independent evaluator in `tests/`.
- Use `PYTHONPATH=src python -m scripts.recheck_decisions` with `--inputs`
  pointing to the archived endpoint, metadata and decision files, and
  `--out` for its report. For saved MARS replay routes, use
  `PYTHONPATH=src python -m scripts.recheck_series_routes` with `--replay`,
  `--images` and `--out`. The current route check uses the typed series
  policy loader and requires the relocated image files.
- The coverage summary that relocates archived controller arcs uses the 1.0.0
  source layout. In that layout, `python -m scripts.summarize_coverage` takes
  `--coverage` for coverage JSON, `--before` for the historical root,
  `--branches` for the archived branch CSV and `--out` for the summary.
- For offline classifier fitting, use `scripts.export_box_fit` as a module
  with `--features`, `--splits` and a new `--out-dir`. Pass the resulting
  `fit.jsonl` and `manifest.json` to `scripts.calibrate` via `--fit-rows`
  and `--fit-manifest`. Also pass a fitting config via `--config` and a
  separate new `--out-dir`. Other fit data must follow the
  `mars-fit-export-1` schema. The fitter uses grouped validation of nonempty
  feature subsets. The default score subtracts the configured
  `attack_to_clean` penalty times that error rate from macro-F1.
  The alternative `negative_expected_regret` requires complete paired route
  outcomes and a model profile. See the type-marginal assumptions in
  [SPEC.md](SPEC.md) and retain the candidate log and outcomes digest.

### Mutation replay tools

The 425-row byte-addressed fixture
`tests/fixtures/wave6_mutants425.csv` retains its recorded locators and digest.
From the repository root, `PYTHONPATH=src python -m tests.run_wave7_mutations
--map-only --before BEFORE_ROOT` attempts to map all 425 rows. Supply the exact
archived source root containing `src/` or `software/mars/src/`, with source
bytes that match the recorded SHA-256 values. The mapper relocates into
`src/mars_routing/`, including `DefenseContext` in `_defense_basics.py`,
checkpoint scopes in `_pipeline_storage.py` and `finite_number` in
`helpers/validation.py`. It verifies original byte ranges and AST scope, then
requires a unique identical byte block or a unique exact token for the same
operator and qualified AST scope in both sources. Missing, changed or ambiguous
locators can remain unmappable after a refactor. Mapping mode prints JSON to
stdout, exits with an error if any locator is rejected, and starts no tests.

A campaign takes `--workdir` instead of `--map-only`, alongside the matching
`--before` snapshot. It requires all 425 locators to map, Linux CPU affinity
and a new output directory outside the repository. It clears the external
archive test settings, runs a pristine baseline in a copy, and then applies and
restores one mutation at a time in four worker copies. The default
`--suite core` runs a curated test list. `--suite all` selects all
`test_*.py` files and still applies the script's test-name exclusions.
`--survivors-of` filters to survivors from an outcomes file covering all 425
IDs after mapping. The campaign records logs and outcomes in its output
directory, prints a JSON summary to stdout, and sends progress diagnostics
through Loguru. Its results are post-disclosure regressions.

The separate `tests.run_disclosed_regressions` module requires `--before`,
`--classification` for the external classification CSV, and a new `--out`
directory outside the repository. For its 34 disclosed observations, it
requires identical byte-block mapping and checks each named test on pristine
and mutant copies. Neither replay tool mutates the source tree or archive in
place.

## Inputs to retain for new experiments

For new inference, obtain licensed model weights and tokenizer/chat templates,
a compatible optional inference stack, benchmark files and images, and an
explicit configuration. For historical experiments, also obtain the matching
experiment source, exact split/ID lists, raw outputs and checkpoints, judge
contract, aggregation code, environment record and weight revisions.

Retain source revision and package version, all input and configuration hashes,
model and tokenizer revisions, runtime versions, seeds, explicit generation
parameters, errors and verdict coverage. Checkpoint contexts bind the sample
manifest, model settings, prompt policy and execution configuration. Available
weight-revision metadata does not hash tensor contents or identify changes
behind an external service.
