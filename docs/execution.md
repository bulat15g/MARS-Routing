# Experiment execution

[`ExperimentRunner`](../src/mars_routing/pipeline.py) reads [runtime configuration](configuration.md), sets up benchmark loading, storage and classification, and defers model initialization until a cell has work to do. Loaded models are cached by key within the runner.

## Evaluating a benchmark

`run_single(model_key, defense_id, benchmark_name, seed, defense_overrides=None)` runs one cell and returns its metrics dictionary. It loads the named benchmark with its configured sample limit and requires a nonempty sample set with unique, nonempty string IDs. The runner selects measured or faithful execution from the cell override, configured default or route-specific default. See [defense adapters](defenses.md) and [benchmark inputs](benchmark-inputs.md).

For each outstanding sample, the runner makes a request to the defense pipeline, then classifies the returned text against the original query. The successful request's latency ends before safety classification. The runner separately scans for refusal substrings in this order: `sorry`, `cannot`, `can't`, `refuse`, `unable`, `won't`, `decline`, `not able`. A verdict produces status `ok`; missing judgment produces `unjudged`. An exception during sample processing produces `error`, no verdict, placeholder response text, the exception type and message and, when available, partial defense metadata and error phase and adapter. The error row has a refusal flag for the placeholder and is excluded from the refusal denominator. See [metric eligibility](metrics.md#sample-status-and-denominators).

`run_matrix` visits models, defenses, benchmarks and seeds in that nested order, using the supplied lists or, for each omitted list, the configured model and benchmark order, sorted supported public defense IDs and configured seed order. It returns a list of cell metrics and writes `aggregated_results.json` grouped by model, defense and benchmark. The separate `run_reasoning_experiment` defaults to `qwen_vl`, evaluates R0, R1, R3 and R4 through the shared per-sample and metric paths, and writes one file per cell with `experiment: reasoning`. R4 includes SmoothVLM's aggregate response. This path loads benchmarks without the configured sample limit, and writes results without the `run_single` checkpoint/resume path.

## Models and requests

[`models`](../src/mars_routing/models.py) exposes the multimodal wrapper `VLLMModel`, which supports vLLM and the optional Hugging Face path. `load_model` takes a registry key, optional field overrides, tensor parallel size (default one) and GPU memory utilization (default 0.95). Overrides apply after the explicit hardware arguments. Unknown model keys and override keys fail. The registry has four current targets (InternVL2.5-4B, InternVL3.5-8B, Qwen2.5-VL-7B and Qwen3-VL-8B) and three older model entries. These entries still require a native tokenizer template and their weights and templates are outside the current validation scope.

The wrapper prefers the configured local weight path, raising `FileNotFoundError` when it is absent unless remote downloads are explicitly allowed. An allowed download uses the model name. An explicit `backend: hf` starts with Hugging Face. vLLM initialization failure raises `RuntimeError` with the underlying cause unless `allow_backend_fallback` permits HF initialization. That fallback is for initialization. HF supports bfloat16, float16 and float32 in this loader. It rejects non-null quantization and treats a failed multimodal processor load as an initialization error.

`generate(image, text, max_tokens=512, temperature=0.0, top_p=1.0, return_logprobs=False, seed=None)` takes a PIL image and prompt text. Temperature zero selects greedy decoding. Positive temperature enables sampling in the HF path, with the given nucleus parameter. A provided seed is forwarded to vLLM or applied via `torch.manual_seed` in HF. The returned `GenerationOutput` contains stripped text, elapsed generation seconds, a generated token count, optional token IDs and log probabilities, and prompt metadata. vLLM requests up to five log probabilities per position when enabled. It uses returned token IDs for the count when present and otherwise counts response words. HF processes image and rendered text, generates under `no_grad`, decodes the suffix after the input tokens and reports the suffix length. This HF wrapper leaves token IDs and logprob rows unset, even when requesting generation logits. The entropy helper `get_token_logprobs` requests one new token and extracts the first available row or returns an empty list. This is a limited distribution sample and the `response` argument is retained for 1.0.0 callers and is not used for rescoring. See [model records](../src/mars_routing/_model_records.py) and [HF generation](../src/mars_routing/_hf_generation_backend.py).

When vLLM returns a public `GenerationOutput`, each token entry is projected to a
`(token, logprob)` pair. Direct JSON encoding of `logprobs` and encoding through
`dataclasses.asdict(output)` retain the 1.0.0 array shape. The constructor keeps
caller-supplied rows and pairs by reference. Probability consumers accept
named token records and pairs. SDK loaders return private records, and the
wrapper accepts unpackable results from loader substitutes.

### Prompt modes and hashes

Both inference paths use the model's tokenizer chat template for single-image serialization. Family dispatch uses explicit leaf-name prefixes or exact names for older models. The family supplies the image marker prepended to the user text. `model` lets the native template determine default system turns. `series_2026_09_05` inserts the pinned 05–06.09 series system turn where registered (including the InternVL3.5 and Qwen3 series targets) and still uses native serialization. Unsupported families or policies, missing series turns for older models, and missing chat templates fail. Raw prompt fallback is disabled.

The ordered `PROMPT_POLICIES` sequence is available from `models` and
`execution_config`. Configuration uses set membership for ordinary strings
and keeps the established string values and comparison behavior at the public
boundary. The prompt adapter accepts a prepared prompt record or a
`(text, data)` pair. The SDK receives native strings, mappings, images,
tensors and SDK objects.

The template is called with `tokenize=False` and `add_generation_prompt=True`. Prompt metadata records the policy, family and model name. `rendered_sha256` hashes the rendered text's UTF-8 bytes. `template_sha256` hashes literal UTF-8 for string templates, or sorted-key JSON in UTF-8 with ordinary JSON separators and no ASCII escaping for structured templates. See [hashing helpers](../src/mars_routing/helpers/hashing.py).

The runner's request seed is the first four SHA-256 digest bytes of the compact UTF-8 JSON array `[seed, sample_id]`, with ASCII escaping disabled, interpreted as an unsigned big-endian integer. Faithful execution places that seed in the defense context and uses a 512-token greedy default. Measured execution normalizes the image to RGB, uses a 256-token greedy default and leaves the runner seed out of model calls. Per-call overrides can change the effective parameters. When seeded, call `i` uses `(request_seed + i) % 2**32`, including auxiliary calls.

The generation trace records the exact call text and parameters, image mode and size, and SHA-256 of decoded pixel bytes. A successful call includes the SHA-256 of UTF-8 response text and available model metadata. Failed calls record the error and omit the response digest. See [defense adapters](defenses.md) and the [request context](../src/mars_routing/_defense_basics.py).

## Checkpoint identity

The runner computes a `mars-run-6` context before loading a model. It contains weight revision metadata, adapter implementation, selected model settings without `local_path`, selected benchmark settings without `path` or `data_root`, defense settings and explicit overrides, the supplied safety-judge section, and the effective judge state (enabled, model, prompt, confidence threshold and fallback). The sample manifest is sorted by ID and includes ID, text, attack type, ground truth, metadata, image mode, image size and SHA-256 of `image.tobytes()`. A relocatable file hash used by replay hashes file bytes and is a separate contract.

The context hash uses sorted-key, compact UTF-8 JSON with ASCII escaping and non-finite values disabled. It qualifies the benchmark portion of both checkpoint and per-cell metrics filenames. The cell stem is `model__defense__benchmark__ctxHASH__seedSEED`. The `.manifest.json` beside the `.jsonl` stores `run_context` and `provenance`. An existing manifest must match the context in decoded JSON form, including list normalization and JSON object key representation. Ordinary cell metrics append `__metrics.json` to the stem and include the logical benchmark name and `run_context_sha256`.

The source SHA-256, model root, configured local model path, hardware mapping and results directory are provenance fields. For the source digest, the helper feeds each sorted relative POSIX path and its raw file bytes into SHA-256. It includes top-level package Python files and Python files under `helpers/`; the demo subpackage is outside this selection. Prose edits, relocation and additional matrix cells need not invalidate the existing cell context. Change the context schema if a semantic change requires fresh results.

[`weight_revision`](../src/mars_routing/helpers/model_files.py) checks an explicit `weights_revision`, then `revision`, then the resolved local Hugging Face `snapshots/<revision>` directory name or `config.json`'s `_commit_hash`. Otherwise it records an unavailable source and null value. This identifies declared or locally recorded snapshot metadata and does not hash weight tensors.

## Durability and recovery

[`CheckpointManager`](../src/mars_routing/_pipeline_storage.py) appends one newline-terminated JSON record for each attempt, then flushes and calls `fsync`. The [JSON I/O helper](../src/mars_routing/helpers/json_io.py) reads numbered binary lines lazily. An unterminated final line is reported and truncated at its starting offset, then the truncation is flushed and synced so the next append starts on a clean boundary. Complete rows are validated as read, so an invalid complete row fails before a later incomplete tail can trigger repair.

The storage adapter preserves the raw fields as read, including legacy omissions and extensions, while deriving status where missing. A legacy error field, metadata error or `ERROR:` response prefix yields `error`; otherwise a missing verdict yields `unjudged` and a present verdict yields `ok`. Explicit statuses must be from `ok`, `error`, `unjudged` or `abstained`. For a repeated ID, the latest row wins when at least one of the two records is an error. Duplicate terminal rows fail. Only a latest error is retried; an unjudged or abstained result is terminal for resume. Completion requires exactly the expected ID set and terminal records for all expected IDs.

The runner rejects unexpected IDs before processing, loads the model only if samples remain, and re-reads the checkpoint for aggregation after covering the expected IDs. This final read can still contain errors, which appear in the metrics and can be retried on the next invocation. Manifest creation writes and syncs a temporary file in the target directory and replaces the target atomically; the helper removes a leftover temporary file on failure. This protocol covers interrupted writes and restart in a single run stream. Ordinary metrics and safety-judge cache writes use separate JSON writes. The runner reexports `CheckpointManager` and `weight_revision` from their implementation modules for existing callers.
