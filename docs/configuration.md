# Runtime configuration

Use [`configs/base.yaml`](../configs/base.yaml) as an example for `ExperimentRunner`. The runner parses YAML through [`mars_routing.helpers.yaml_io.read_yaml`](../src/mars_routing/helpers/yaml_io.py) and validates it with [`ExecutionConfig`](../src/mars_routing/execution_config.py). The isolated parser uses PyYAML's `safe_load`. File-based settings need the optional YAML dependency. The same YAML files ship as package data under `mars_routing.configs`.

## Experiment and benchmark settings

| Section | Fields and behavior |
| --- | --- |
| `experiment` | `results_dir`, `checkpoint_dir` and an ordered `seeds` list or tuple of integers. Order and duplicate seeds are preserved. `name`, `description` and `log_dir` in the example are outside these typed runner settings. |
| `hardware` | Defaults to `gpus: 1` and `gpu_memory_utilization: 0.95`. GPU count is a positive integer, utilization is finite and in `(0, 1]`, and booleans are rejected for both. These settings feed the model factory's tensor parallelism and utilization. The example YAML explicitly uses `0.90`. |
| `benchmarks` | `data_root`, `allow_synthetic` (default `false`) and named entries in YAML order. Each entry has `num_samples` (default `100`, also accepts null) and `attack_type` (default `unknown`, also accepts null). The literal `clean` enables clean-only metrics. See [benchmark inputs](benchmark-inputs.md). |
| `safety_judge` | `enabled` defaults to `false` for the runner, `openai_model` to `gpt-4o-mini` and `allow_keyword_fallback` to `false`. The constructor's `use_gpt_judge` supersedes the YAML setting when supplied, including `False`. The remote client uses SDK configuration such as `OPENAI_API_KEY` from the environment. |

For results and checkpoints, the runner picks a nonempty constructor argument, then a nonempty `MARS_RESULTS_DIR` or `MARS_CHECKPOINT_DIR`, then YAML. For benchmark data it uses `MARS_DATA_ROOT` when set, otherwise YAML. `ExecutionConfig.from_mapping` also accepts a direct `data_root` override. Relative paths are interpreted from the current working directory. The declared data-root key is still required by the benchmark settings reader.

The runner validates once and binds its `ExecutionConfig` for its lifetime. Construct a new runner to use different validated settings and a fresh model cache. The typed model and benchmark maps are read-only views. `manifest_source` returns a deep copy of the original input fields, including extensions and the distinction between omitted and explicitly supplied settings. The [checkpoint context](execution.md#checkpoint-identity) uses this original input selectively.

The runner's `config` setter also accepts an in-memory mapping before an
`ExecutionConfig` has been bound.

To inspect the settings without initializing a model, run this from the checkout with the source package and PyYAML available.

```python
from mars_routing.execution_config import ExecutionConfig
from mars_routing.helpers.yaml_io import read_yaml

settings = ExecutionConfig.from_mapping(read_yaml("configs/base.yaml"))
print(list(settings.benchmarks.named), settings.experiment.seeds)
```

## Model settings

Each named model entry requires a nonempty `name`; `local_path` defaults to that name in YAML. The constructed [`ModelConfig`](../src/mars_routing/models.py) checks that `local_path` resolves to text via the path protocol. It defaults to `bfloat16`, null `quantization`, `backend: vllm`, `max_model_len: 4096`, `trust_remote_code: true`, `prompt_policy: model`, and download and fallback both disabled. `dtype` must be nonempty text and quantization must be text or null. Backend is `vllm` or `hf`. Length accepts a positive integer, vLLM's `-1` sentinel or null. Download, fallback and remote-code flags must be booleans.

`load_model_from_yaml(path, model_key)` builds the same public config and initializes the selected model. To use the registry instead, set `MARS_MODELS_DIR` before importing `models`. Its paths are resolved at import from that directory, which defaults to `./models`. A registry caller can also supply `local_path` through `config_override`. See [model loading and request modes](execution.md#models-and-requests) for backend and prompt behavior.

## Defense settings and catalogue

The runner accepts `adapter_implementation: measured` or `faithful`. An explicit cell override takes precedence over the configured default. With neither, registered public routes in `DEFENSE_CONFIGS` select measured execution and other IDs select faithful execution. See [defense adapters](defenses.md) for support and parameter semantics.

The YAML settings recognize `defense_params.rapguard` (`rationale_template`, `self_check_prompt` and `max_retries`, default two), `defense_params.adashield.mode` (default `static`), and `defense_params.smoothvlm` (`num_samples`, `mask_prob`, `patch_size`, defaults 10, 0.3 and 16). These sections are parsed and recorded for checkpoint identity. In `run_single` the pipeline builder receives the selected implementation and explicit `defense_overrides`. The YAML sections are not passed through as those overrides. Adapter override settings also include `adashield_mode`, `entropy_threshold` (0.65), `consistency_samples` (5) and `consistency_temperature` (0.7).

[`load_defense_templates`](../src/mars_routing/template_config.py) reads [the archived catalogue](../configs/defense_templates.yaml) as typed metadata. It requires the complete D0–D7 catalogue, a nonempty description, an ordered list of distinct supported component names, a boolean support flag and optional blocked reason per entry. The execution section requires `model_first`, a boolean `baseline_first` and positive integer `checkpoint_frequency`. The runtime reads active support from the defense registry. The catalogue's flags and execution fields describe the archived configuration.
