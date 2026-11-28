# CPU test guide

From the repository root, install the `test` extra and collect or run the suite.

```sh
python -m pip install '.[test]'
PYTHONPATH=src python -m pytest --collect-only -q tests
PYTHONPATH=src python -m pytest -q -rs tests
```

The tables list inputs beyond the base package and pytest. Most cases construct
their own data, and inference and judge calls use CPU substitutes. Cases that
need external inputs skip when those inputs are absent. The [archival reproduction
guide](../PROVENANCE.md#archival-reproduction) describes how to supply them.
File names are preserved for links in the 1.0.0 release evidence.

On Python 3.10 and 3.12, the repository's CPU test workflow
first smoke-tests the installed wheel outside the checkout by running the demo
and verifying the bundled series policy digest. It then runs the source CPU
suite from the checkout with `PYTHONPATH=src`. See the
[historical evidence](../PROVENANCE.md#historical-evidence) for archived CPU,
Lean, trace, coverage and mutation results and their scope.

Result checks use named dataclass fields. Serialization checks compare the JSON
shapes of saved routes, fit exports, generation outputs, and metric results.

## Reading order

1. Start with [routing and the factory](test_routing_factory.py) and
   [saved tree policies](test_configured_routing.py). Follow a sample from route
   selection to a defense built with a mock model.
2. Read [experiment checkpoints](test_pipeline_contract.py) and
   [metric eligibility](test_metrics_contract.py) to see how the runner records
   results and how those results count toward the reported rates.
3. Read [table evaluation](test_policy_tables.py) and [tree fitting](test_calibration_contract.py)
   for the inputs and outputs of offline policy work.
4. Use the [independent trace comparisons](test_wave7_semantics.py) and
   [domain counts](test_wave10_domains.py) to see how larger finite spaces
   are checked. Then choose a focused contract below.

## Test modules

### Routing

The first four modules cover route selection under latency budgets, including
covering mode.

| File | What it checks | Inputs or dependencies |
|---|---|---|
| [test_routing_factory.py](test_routing_factory.py) | Twelve routing cells, route-to-defense mappings, budget failures and verdicts through the factory | Synthetic images and substitute models |
| [test_measured_routing.py](test_measured_routing.py) | Coverage, minimum cost under latency budgets, and selection and execution from saved tables | Finite input tables, synthetic images and substitute inference |
| [test_wave3_routing.py](test_wave3_routing.py) | Assigned and covering selection, budget constraints, and loading the router by file path | Synthetic images and costs. The reference loader case needs `MARS_ARCHIVE_LOADER`. |
| [test_wave6_routing_contract.py](test_wave6_routing_contract.py) | Feature and budget boundaries, saved-tree validation, and canonical policy JSON | Hand-built images, costs and in-memory policies |
| [test_wave3_features.py](test_wave3_features.py) | Range compression, scaling, patch windows and feature invariances | Synthetic arrays and images |

### Saved policies

For the series policy hash and invalid documents, start with
[deployment and series validation](test_wave8_contract.py), then see the
[measured-executor comparison](test_wave5_contract.py) and
[holdout-to-execution checks](test_wave10_contract.py).

| File | What it checks | Inputs or dependencies |
|---|---|---|
| [test_configured_routing.py](test_configured_routing.py) | Saved tree validation and policy hashing, trace provenance and dispatch through the factory | In-memory tree policy and substitute model |
| [test_wave8_contract.py](test_wave8_contract.py) | Explicit deployment inputs, invalid saved series configs and weight revision metadata | Bundled series policy, substitute model and temporary files |
| [test_wave10_contract.py](test_wave10_contract.py) | Holdout decision through execution, validation order, isolated requests and trace evidence | Bundled series policy, synthetic grouped outcomes, fixed response tapes and trace audit source |

### Adapters and execution

| File | What it checks | Inputs or dependencies |
|---|---|---|
| [test_wave2_contract.py](test_wave2_contract.py) | Routing validation, judge cache identity, and defense call order, seeds and evidence | Synthetic images, substitute judges and models, and temporary checkpoint files |
| [test_wave3_execution.py](test_wave3_execution.py) | Prompt permutations, voting and entropy checks, request seeds, and checkpoint recovery | Substitute models and judges, and temporary JSON and JSONL files |
| [test_wave4_models.py](test_wave4_models.py) | Native and series prompt templates, prompt digests, model registry and executor behavior | PyYAML, temporary YAML, and substitute tokenizer and engine |
| [test_wave6_execution_contract.py](test_wave6_execution_contract.py) | Measured and faithful call arguments, aggregation and safety checks | Synthetic images and an inference oracle |
| [test_smoothvlm_parity.py](test_smoothvlm_parity.py) | Complete copy groups, vote ties, response selection, and reference aggregation parity | Fixed responses and a substitute model. Reference comparisons need `MARS_AGGREGATION_SOURCE`. |
| [test_wave7_semantics.py](test_wave7_semantics.py) | Independent selection and execution traces over finite cost, state and response domains | [Independent interpreter](semantic_reference.py), synthetic images and fixed response tapes |
| [test_wave7_spec_rows.py](test_wave7_spec_rows.py) | Invalid hook results, selection errors before inference, and combined traces | Synthetic images, custom hooks and a counting inference oracle |
| [test_wave8_regressions.py](test_wave8_regressions.py) | Targeted checks for disclosed routing, policy, defense and runner mutations | In-memory policies, synthetic images, substitute models and temporary files. Five probes need PyYAML. |
| [test_wave10_domains.py](test_wave10_domains.py) | Distinct finite argument counts, trace counts and nonconstant covering replacements | Independent interpreter, finite input sets and fixed response tapes |

### Runner and checkpoints

For resume and recovery, also see the [execution recovery cases](test_wave3_execution.py)
and the [judge cache and checkpoint cases](test_wave2_contract.py).

| File | What it checks | Inputs or dependencies |
|---|---|---|
| [test_pipeline_contract.py](test_pipeline_contract.py) | Status for failed and unjudged samples, checkpoint retry, and metric identity on resume | Substitute benchmark, model and judge, and temporary JSONL |
| [test_wave6_runner_contract.py](test_wave6_runner_contract.py) | Runner settings, sample seeds, checkpoint provenance, matrix defaults and summaries | Temporary outputs and substitute models and judges. YAML configuration cases need PyYAML. |
| [test_data_model_contract.py](test_data_model_contract.py) | Benchmark opt-ins and model loading, download and fallback settings | Temporary data and substitute model backends |

### Metrics

| File | What it checks | Inputs or dependencies |
|---|---|---|
| [test_metrics_contract.py](test_metrics_contract.py) | Status and verdict denominators, judge fallbacks, and seed aggregation | In-memory results, substitute judge and temporary cache |

### Offline policies and calibration

| File | What it checks | Inputs or dependencies |
|---|---|---|
| [test_policy_tables.py](test_policy_tables.py) | Optimal table and route choice, worst-case values and deterministic ties | Finite outcome and probability tables |
| [test_wave3_row_policy.py](test_wave3_row_policy.py) | Paired-row objectives, adversarial bounds and regret | Enumerated and seeded row matrices |
| [test_calibration_contract.py](test_calibration_contract.py) | Fit export validation, grouped selection and fitted-tree traversal parity | Synthetic fit rows and manifests. Fitting case needs scikit-learn. |
| [test_wave3_calibration.py](test_wave3_calibration.py) | Held-out confusion, regret-based scoring and fit outcomes | Synthetic grouped rows. Fitting case needs scikit-learn. |

### Archive comparisons and replay

| File | What it checks | Inputs or dependencies |
|---|---|---|
| [test_legacy_routing.py](test_legacy_routing.py) | Routing and feature parity, reference selector monotonicity, and explicit profile overrides | Bundled selector fixture. Reference comparisons need `MARS_BEFORE_SRC` and `MARS_COMPAT_INPUTS`. |
| [test_wave5_contract.py](test_wave5_contract.py) | Measured executor parity, grouped decisions and failure traces | Bundled series policy, generated fixtures and substitute inference. Executor comparisons need `MARS_SERIES_EXECUTOR` and its dependency environment. |
| [test_wave5_replay.py](test_wave5_replay.py) | Balanced cohort sampling and label agreement with unresolved rows | In-memory series rows, input maps and labels |

## Archive tools and inputs

| Path | Purpose |
|---|---|
| [run_wave7_mutations.py](run_wave7_mutations.py) | Map the 425 disclosed mutation locators against the matching source and optionally rerun the corresponding regressions. [Mutation replay tools](../PROVENANCE.md#mutation-replay-tools) |
| [run_disclosed_regressions.py](run_disclosed_regressions.py) | Replay 34 disclosed separating observations using the matching source and classification CSV. [Mutation replay tools](../PROVENANCE.md#mutation-replay-tools) |
| [package_snapshot.py](package_snapshot.py) | Create or verify the deterministic test snapshot with its payload manifest. [Version and reproduction](../SPEC.md#версия-и-воспроизведение) |
| [fixtures/](fixtures/) | Bundled test inputs, including the pinned historical selector reference and the mutation locator CSV. |
| [evidence/](evidence/) | Compact archived result records. [Historical evidence](../PROVENANCE.md#historical-evidence) |
