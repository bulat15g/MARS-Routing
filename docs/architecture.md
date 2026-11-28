# Runtime architecture

1. [Routing](routing.md) ([`routing.py`](../src/mars_routing/routing.py)) extracts image features and assigns an attack type and model tier.
2. [Saved policies](policies.md) ([`configured_routing.py`](../src/mars_routing/configured_routing.py), [`series_policy.py`](../src/mars_routing/series_policy.py)) use features and a tier to select a route and record its trace.
3. [Defenses](defenses.md) ([`defenses.py`](../src/mars_routing/defenses.py)) turn a selected route into ordered hooks and model calls.
4. [Experiment execution](execution.md) ([`pipeline.py`](../src/mars_routing/pipeline.py)) runs benchmark samples through configured defenses and checkpoints the responses and judgments.
5. [Metrics](metrics.md) ([`metrics.py`](../src/mars_routing/metrics.py)) summarize the recorded outcomes and aggregate across seeds.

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
| [`records`](../src/mars_routing/helpers/records.py) | Provide positional access to named dataclass results. |

Callers choose the encoding for each format. See [checkpoint identity](execution.md#checkpoint-identity) and [saved policy formats](policies.md).

## Result records

Use named fields in new code, such as `selection.route` and `selection.trace`.
Positional access works for code and tests written for 1.0.0. Dataclasses
using [`PositionalRecord`](../src/mars_routing/helpers/records.py) implement
`Sequence` in field order. They support unpacking, indexing, tuple slices,
`index`, `count` and sequence patterns. Equality compares field tuples with
the same record class or with a tuple. Hashing requires hashable fields.
For JSON-compatible fields, `json.dumps(tuple(result))` produces the 1.0.0
positional array. Explicit `to_wire()` methods retain their declared formats.

## Dependency boundaries

The base package depends on NumPy, Pillow and Loguru. Public modules import
without optional SDKs. Call sites for file reading, offline fitting, model
inference and optional scoring load their adapters when invoked.

| Feature | Isolated implementation |
| --- | --- |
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
