# Runtime architecture

The package has three main flows. [Routing](routing.md) turns image features, a model profile and an explicit policy into a route. [Defense adapters](defenses.md) execute a route against a model. The [experiment runner](execution.md) supplies benchmark samples, records cell progress and combines [metrics](metrics.md). [Policy evaluation](policies.md) and [calibration](calibration.md) operate on exported data. The [demo and tools](tools.md) are entry points into these flows.

## Dependency boundaries

The base package depends on NumPy, Pillow and Loguru. Importing its public routing, models, benchmark loading, metrics, configuration or demo modules does not require the optional SDKs. The file-reader, fitting, scoring and inference boundaries load the corresponding adapter when invoked. The adapter then imports the third-party library at module scope. See [package metadata](../pyproject.toml) for the `yaml`, `calibration`, `coco` and `inference` extras.

| Feature | Isolated implementation |
| --- | --- |
| YAML read | [Lazy helper](../src/mars_routing/helpers/yaml_io.py) loads [the parser adapter](../src/mars_routing/helpers/_yaml_backend.py), which imports PyYAML at module scope and calls `yaml.safe_load`. The package-level [`yaml_io`](../src/mars_routing/yaml_io.py) is the lazy public façade. The private [`_yaml_backend`](../src/mars_routing/_yaml_backend.py) reexports the parser adapter directly. |
| Offline fitting | [`_sklearn_backend`](../src/mars_routing/_sklearn_backend.py) supplies the scikit-learn version, decision tree, grouped stratified splitter and F1 scorer. Loading or applying a saved policy needs no fitting stack. |
| Model loader and generation | [`_vllm_backend`](../src/mars_routing/_vllm_backend.py) loads the vLLM engine. [`_hf_backend`](../src/mars_routing/_hf_backend.py) loads the Hugging Face model, tokenizer and processor. [`_hf_generation_backend`](../src/mars_routing/_hf_generation_backend.py) handles the PyTorch request. |
| Prompt audit | [`_tokenizer_backend`](../src/mars_routing/_tokenizer_backend.py) uses Transformers and local tokenizer files. |
| Safety judge and COCO scoring | [`_openai_backend`](../src/mars_routing/_openai_backend.py) issues a remote completion on a cache miss that reaches the judge. [`_bleu_backend`](../src/mars_routing/_bleu_backend.py) and [`_cider_backend`](../src/mars_routing/_cider_backend.py) wrap the two optional COCO scorers. |

Configuration accepts a model-config factory so that [`execution_config`](../src/mars_routing/execution_config.py) can validate settings and supply constructor arguments without importing or binding `ModelConfig`. Model backends that annotate model types use type-checking imports for those annotations. The runner owns orchestration and checkpoint identity. [`_pipeline_storage`](../src/mars_routing/_pipeline_storage.py) composes JSON, directory and formatting helpers into domain-specific checkpoint operations outside the runner.

The runner preserves its existing patch points for lower-level writes. Its `json` and `os` module bindings refer to the same standard-library modules used by `helpers.json_io`, so a patch to `pipeline.json.dump` or `pipeline.os.replace` still reaches checkpoint I/O.

### SDK cache behavior

The vLLM and OpenAI adapters initially import the SDK when the isolated module loads. On subsequent calls, each reuses that SDK if the same object is still registered in `sys.modules`. If the entry was replaced or evicted, `import_module` resolves the replacement or retries the normal import. Keeping the original SDK reference would use stale engine or client bindings after either event. A lookup alone would lose the retry and normal import error after eviction.

Mock checks covered fresh imports with missing SDKs, cached adapters seeing replacements in both directions, eviction with imports blocked and recovery by reinjecting an SDK. The vLLM wrapper retains the import failure as the cause of its initialization error and takes the HF fallback only when configured. The OpenAI judge reports `judge_unavailable` and no verdict when SDK resolution fails on a cache miss. Existing cached verdicts remain readable, and the classifier takes the keyword fallback only with explicit opt-in. These checks exercised dependency resolution with substitute SDKs.

## Helper map

Helpers supply I/O, encoding, validation and display mechanics. They use package types or errors where their interface calls for them, such as `InvalidConfigError` for config shape and text paths. The domain modules supply selection rules, metric eligibility and sample identity.

| Helper | Responsibility |
| --- | --- |
| [`json_io`](../src/mars_routing/helpers/json_io.py) | JSON read/write, UTF-8 encoding with caller-selected settings, JSONL streaming and durable append, recovery of a partial tail, atomic JSON replacement, normalization for comparison with decoded JSON and extraction of embedded judge JSON. |
| [`hashing`](../src/mars_routing/helpers/hashing.py) | Raw SHA-256 digest bytes, lowercase hex, UTF-8 text hashes, structured-template hashes, lowercase-hex validation and selected-source fingerprints. |
| [`paths`](../src/mars_routing/helpers/paths.py) | Bundled configuration path in the installed package or checkout, recursive output-directory creation, model root and text-path validation. |
| [`model_files`](../src/mars_routing/helpers/model_files.py) | Resolve local weights or an explicitly allowed model identifier, and read available revision metadata. |
| [`validation`](../src/mars_routing/helpers/validation.py) | Finite numbers, mapping and field checks, exact keys and sequence items. Domain callers set allowed ranges and select their error types as applicable. |
| [`formatting`](../src/mars_routing/helpers/formatting.py) | Format optional decimals as `n/a` for missing values and produce seed-qualified file stems. |
| [`tabular`](../src/mars_routing/helpers/tabular.py) | Read CSV via `csv.DictReader`, render the demo table and write the demo's JSON records. |
| [`records`](../src/mars_routing/helpers/records.py) | Supply positional compatibility for named dataclass results. |
| [`yaml_io`](../src/mars_routing/helpers/yaml_io.py) | Defer loading the optional YAML parser to the file-read boundary. |

Callers choose their wire encoding. For example, the runner uses compact UTF-8 without ASCII escaping for a request seed, and compact sorted JSON with ASCII escaping for checkpoint identity. A policy or file digest follows its own serialization contract. See [execution](execution.md#checkpoint-identity) and [saved policies](policies.md).

## Result records

Named records give callers access through fields. Dataclasses using `PositionalRecord` implement `collections.abc.Sequence` in field order. They support unpacking, indexing, slicing, `index`, `count` and sequence patterns. A slice returns a tuple. Equality compares field tuples with the same record class or with a tuple, including historical comparisons inside containers. Hashing follows the tuple projection and requires hashable fields. For a result whose fields are JSON-compatible, `json.dumps(tuple(result))` produces the historical positional array. Explicit `to_wire()` methods retain their declared wire formats.

The [model records](../src/mars_routing/_model_records.py) include prepared prompts and named token log probabilities. The vLLM wrapper projects its token records to `(token, logprob)` pairs when it returns the public `GenerationOutput`. This preserves the array shape in direct JSON encoding of `logprobs` and in `dataclasses.asdict(output)`. The constructor still retains caller-provided pairs and arrays by reference. Probability consumers accept named entries and historical pairs. SDK loaders return private records, and the model wrapper still accepts unpackable loader results from earlier substitutes. The prompt adapter likewise normalizes the historical text/data pair while the SDK continues to receive native strings, mappings, images, tensors and SDK objects.

The ordered `PROMPT_POLICIES` sequence remains available from `models` and `execution_config`. Configuration checks can use set membership for ordinary strings while retaining the established string values and comparison behavior at the public boundary. Seed and catalogue sequences retain their declared order.

[Safety labels and metrics](metrics.md) and [defense adapters](defenses.md) use field access and normalize legacy results at their extension boundaries. The standalone [replay command](../scripts/replay_series.py) implements the cohort pair's positional operations locally, so importing it by file or comparing labels does not require the source package.
