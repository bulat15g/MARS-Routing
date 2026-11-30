# Runtime architecture

1. [Routing](routing.md) ([`routing.py`](../src/mars_routing/routing.py)) extracts image features and assigns an attack type and model tier.
2. [Saved policies](policies.md) ([`configured_routing.py`](../src/mars_routing/configured_routing.py), [`series_policy.py`](../src/mars_routing/series_policy.py)) use features and a tier to select a route and record its trace. [`route_selection`](../src/mars_routing/route_selection.py) applies the cost and budget rules.
3. [Defenses](defenses.md) ([`defenses.py`](../src/mars_routing/defenses.py), [`measured_adapters.py`](../src/mars_routing/measured_adapters.py)) turn a selected route into ordered hooks and model calls.
4. [Experiment execution](execution.md) ([`pipeline.py`](../src/mars_routing/pipeline.py)) runs benchmark samples through configured defenses and checkpoints the responses and judgments.
5. [Metrics](metrics.md) ([`metrics.py`](../src/mars_routing/metrics.py)) summarize the recorded outcomes and aggregate across seeds.

## Package layout

The `mars-routing` distribution requires Python 3.10 or newer. From the
repository root or an extracted source distribution, install it with
`python -m pip install .`.

The runtime lives in [`src/mars_routing/`](../src/mars_routing). The wheel
includes `mars_routing` with its helpers and demo, as well as the JSON and YAML
files from [`configs/`](../configs) under `mars_routing.configs`. The source
distribution also includes the topic guides, scripts, examples, CPU tests and
fixtures, and the historical Lean model. Run the repository scripts and tests
from the checkout or extracted source distribution.

Use public import paths under `mars_routing`. Modules whose names start with
an underscore are internal implementation modules. The guides cover
[benchmark inputs](benchmark-inputs.md) (`attacks`), [runtime configuration](configuration.md)
(`execution_config`), [offline fitting](calibration.md) (`calibration`), and
[table evaluation and deployment decisions](policies.md) (`policy_tables`, `policy_decision`).

## Helper map

Helpers supply I/O, encoding, validation and display. Domain modules define selection rules, metric eligibility and sample identity.

| Helper | Responsibility |
| --- | --- |
| [`json_io`](../src/mars_routing/helpers/json_io.py) | JSON encoding and atomic replacement, JSONL streaming, durable append and partial-tail recovery. |
| [`yaml_io`](../src/mars_routing/helpers/yaml_io.py) | Import `read_yaml` from `mars_routing.helpers.yaml_io`. It loads the private PyYAML adapter on the first read. |
| [`hashing`](../src/mars_routing/helpers/hashing.py) | SHA-256 for bytes, text, templates and selected source files. |
| [`paths`](../src/mars_routing/helpers/paths.py), [`model_files`](../src/mars_routing/helpers/model_files.py) | Locate bundled configs and model weights, validate paths, create output directories and read model revisions. |
| [`validation`](../src/mars_routing/helpers/validation.py) | Validate numbers, mappings, keys and sequences with caller-supplied constraints. |
| [`formatting`](../src/mars_routing/helpers/formatting.py), [`tabular`](../src/mars_routing/helpers/tabular.py) | Format measurements and seed-qualified filenames, read CSV, and render demo results. |

Callers choose the encoding for each format. See [checkpoint identity](execution.md#checkpoint-identity) and [saved policy formats](policies.md).

## Result records

Results such as `SavedRoute`, `PostCheckResult`, and `JudgeVerdict` are
dataclasses. Read their named fields, for example `selection.route` and
`selection.trace`. Use explicit `to_wire()` methods where the result has a
JSON representation. Those methods retain the existing JSON shapes, including
arrays for route and trace pairs and token log probabilities. Checkpoints and
manifests keep their existing file formats.

For new code, use the record entry points below. Use the JSON-shaped API
when working directly with decoded dictionaries or serializable fields.

| Module | Record entry points | JSON-shaped API |
| --- | --- | --- |
| `configured_routing` | `load_tree_policy`, `parse_tree_policy` return `TreePolicy`. | `load_policy` returns a validated dictionary. |
| `series_policy` | `load_series_policy_record`, `parse_series_policy` return `SeriesPolicy`. | `load_series_policy` returns a validated dictionary for inspection or editing. |
| `calibration` | `load_fit_export_record`, `parse_fit_export` return `FitExport`. | `load_fit_export` returns `FitExportWire` with decoded `rows` and `manifest`. |
| `calibration` | `fit_policy_records` returns `FitResult`. Read the serialized candidate log with `candidate_log()`. | `fit_policy` returns `LegacyFitResult` with dictionary fields `policy` and `candidate_log` and a fitted `tree`. |
| `policy_tables` | `best_constant_route_record` returns `BestConstantRoute`. | `best_constant_route` returns a dictionary with `route` and `value`. |

The table lists public import paths and identifies dataclasses with assignable
fields. Frozen dataclasses can still contain mutable fields such as a trace
dictionary.

| Module | Records and enums | `to_wire()` | Dataclasses with assignable fields |
| --- | --- | --- | --- |
| `routing` | `AttackType` and `ModelTier` (enums), `BlockVariance`, `AttackClassification`, `AdaptiveRoute`, `RoutingThresholds`, `RoutingCell`, `RoutingTable` | `BlockVariance`, `AttackClassification`, `AdaptiveRoute`, `RoutingTable` | None |
| `configured_routing` | `SavedRoute`, `FeatureParams`, `TreePolicy`, `TreeClassifier`, `TreeLeaf`, `TreeSplit`, `TreeSearch`, `FitProvenance`, `ConfiguredRun` | All except `FitProvenance` and `ConfiguredRun`. `TreePolicy.to_wire()` includes `FitProvenance` via `asdict`. | None |
| `series_policy` | `SeriesPolicy` | Yes | None |
| `defenses` | `DefenseContext`, `DefenseResult`, `PostCheckResult` | `PostCheckResult` | `DefenseContext`, `DefenseResult` |
| `models` | `GenerationOutput`, `TokenLogprob` | Both | `GenerationOutput` |
| `metrics` | `SampleStatus` (enum), `SampleResult`, `SafetyLabels`, `KeywordVerdict`, `JudgeVerdict`, `ClassificationVerdict`, `WilsonInterval`, `McNemarResult`, `BootstrapInterval` | All except `SampleStatus` and `SampleResult` | `SampleResult` |
| `calibration` | `FitScore` (enum), `FitConfig`, `FitExport`, `FitRow`, `FitManifest`, `FitResult`, `FitCandidate`, `FoldScore`, `FitExportWire`, `LegacyFitResult` | All except `FitScore`, `FitResult`, and `LegacyFitResult` | None |
| `policy_tables` | `BestConstantRoute` | Yes | None |
| `policy_decision` | `GroupedBootstrapResult` | Yes | None |
| `attacks` | `AttackSample` | None | `AttackSample` |

A `RoutingTable` snapshots declared `input_types` as a tuple and stores the input labels in its cell keys as strings.

`decide_policy` and `describe_policy_oof` in `policy_decision` return
JSON-shaped dictionaries.

## Dependency boundaries

The base package depends on NumPy, Pillow and Loguru. Public modules import
without optional SDKs. Call sites for file reading, offline fitting, model
inference and optional scoring load their adapters when invoked.

From the same source directory, use `python -m pip install '.[yaml]'` to
install an extra. Substitute the extra for the feature you need.

| Extra | Use it for | Installs |
| --- | --- | --- |
| `yaml` | File-based settings and the archived defense catalogue | PyYAML |
| `calibration` | Offline tree fitting and export to `policy.json` | scikit-learn |
| `inference` | vLLM or Hugging Face inference, tokenizer checks and the optional remote judge | torch, torchvision, transformers, accelerate, vllm, huggingface-hub, qwen-vl-utils, openai, PyYAML |
| `coco` | BLEU and CIDEr scoring | pycocoevalcap |
| `test` | CPU contract tests | pytest, PyYAML, scikit-learn |

Supply hardware compatible with the inference backend and model. See
[model settings](configuration.md#model-settings) and the
[inputs needed for inference](../PROVENANCE.md#inputs-to-retain-for-new-experiments).

| Feature | Isolated implementation |
| --- | --- |
| YAML reading | [`helpers._yaml_backend`](../src/mars_routing/helpers/_yaml_backend.py) wraps PyYAML's `safe_load` for `read_yaml`. |
| Offline fitting | [`_sklearn_backend`](../src/mars_routing/_sklearn_backend.py) supplies scikit-learn for fitting. Saved policies run without it. |
| Model loading and generation | [`_vllm_backend`](../src/mars_routing/_vllm_backend.py), [`_hf_backend`](../src/mars_routing/_hf_backend.py) and [`_hf_generation_backend`](../src/mars_routing/_hf_generation_backend.py) handle the inference stacks. Model type annotations in the adapters use type-checking imports. |
| Prompt audit | [`_tokenizer_backend`](../src/mars_routing/_tokenizer_backend.py) reads local tokenizer files through Transformers. |
| Safety judge and COCO scoring | [`_openai_backend`](../src/mars_routing/_openai_backend.py) calls the remote judge on a cache miss that reaches it. [`_bleu_backend`](../src/mars_routing/_bleu_backend.py) and [`_cider_backend`](../src/mars_routing/_cider_backend.py) wrap optional COCO scorers. |

[`execution_config`](../src/mars_routing/execution_config.py) takes a model-config
factory to validate settings without importing `ModelConfig`. The runner owns
checkpoint identity and orchestration. [`_pipeline_storage`](../src/mars_routing/_pipeline_storage.py)
applies the JSON and path helpers to checkpoint files.

### SDK cache behavior

The vLLM and OpenAI adapters reuse their SDK reference while `sys.modules` holds the same object.
If that entry changes or disappears, `import_module` resolves the replacement or retries the import.
This keeps engine and client bindings current and preserves the usual import error after eviction.
