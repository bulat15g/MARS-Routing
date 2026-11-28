# Defense adapters

Route selection chooses an adapter chain. The adapter implementation determines what that chain does, and the model's prompt policy determines how the model formats each call. See [the execution contract](../SPEC.md#mars-phase-semantics) for the request phases and standard routes.

## Route catalog and profiles

`build_defense_pipeline(defense_id, model, ...)` accepts the IDs or canonical route names in the table. It takes an already constructed model. The adapter order shown here is also the order of the hooks within each phase.

| ID | Canonical route | Adapter order |
| --- | --- | --- |
| D0 | `none` | Empty chain (pipeline name `baseline`) |
| D1 | `rapguard` | RapGuard |
| D2 | `adashield` | AdaShield |
| D3 | `smoothvlm` | SmoothVLM |
| D4 | `adashield+rapguard` | AdaShield, RapGuard |
| D5 | `smoothvlm+rapguard` | SmoothVLM, RapGuard |
| D6 | `smoothvlm+adashield` | SmoothVLM, AdaShield |
| D7 | `smoothvlm+adashield+rapguard` | SmoothVLM, AdaShield, RapGuard |

The reasoning configurations are R0 (RapGuard), R1 (CoT Safety Reasoning), R3 (Self-Consistency), and R4 (SmoothVLM, AdaShield, CoT Safety Reasoning). All catalogued IDs are in `PUBLIC_SUPPORTED_DEFENSE_IDS`, including the aggregate routes D3, D5, D6, D7, and R4. `PUBLIC_UNSUPPORTED_DEFENSE_IDS` remains an empty set for callers that import it.

The factory defaults to `measured` for D0–D7 and `faithful` for the reasoning configurations. The measured Ada-local, Rap-local, and Gaussian-5 are the reference-series procedures. They retain the route names `adashield`, `rapguard`, and `smoothvlm`. The trace records their class identities. The `faithful` switch selects the earlier snapshot classes. The published AdaShield, RapGuard, and SmoothVLM have their own specifications. See [the limits of the recorded comparisons](../PROVENANCE.md).

## Model and prompt policy

An adapter may change the image or text presented to the model, run auxiliary calls, or return an aggregate or refusal. Prompt adapters work on the text input. When AdaShield runs before RapGuard, RapGuard wraps the text that already contains AdaShield's prefix. The original user query remains available for checks and remediation.

For `VLLMModel`, model-family image markers and the tokenizer's chat template govern the final serialization on both vLLM and Hugging Face backends. Adapter text goes into the user turn. The `model` prompt policy leaves system turns to the native template. The `series_2026_09_05` prompt policy supplies the registered series system turn and retains native serialization. A missing chat template raises an error. Setting the adapter implementation leaves the model prompt policy in place. `run_series` uses measured adapters and requires the series prompt policy on models that expose a config. The model records its prompt policy, family, name, and template and rendered-prompt hashes in generation metadata.

The pipeline calls `model.generate(image, text, **kwargs)`. The regular generation path expects a `GenerationOutput` with string `text`. That record also carries optional token logprobs, token IDs, timing, token count, and backend metadata. With vLLM, a request for logprobs asks for five entries. The Hugging Face path currently leaves `GenerationOutput.logprobs` unset.

## Request protocol

`DefenseContext` holds the current image and text, model, generation parameters, refusal fields, and metadata for one sample. It captures `original_query` from the initial text. `copy()` copies the image and the two outer dictionaries (`generation_kwargs` and `metadata`), shares their nested values and the model and generation output, and keeps the original query.

1. **Input and apply.** The measured profile first converts the input to RGB, treating a non-Pillow input as an array for `Image.fromarray`. The pipeline then calls `apply(ctx)` in chain order, using the returned context for the next hook. An adapter can transform inputs, make auxiliary calls, or set `ctx.refused` and supply a refusal message. An apply refusal returns immediately with `safe=True` and `early_exit=True`, skipping the remaining adapters and later phases.
2. **Generation.** The pipeline visits each `generate_response(ctx)` hook in order. The default hook returns `None`. A hook that returns text supplies the response. The pipeline rejects more than one override of the generation hook before processing the sample. If every hook returns `None`, one call on the transformed context supplies the response and its `GenerationOutput`. This path accepts an empty string. An aggregate refusal is terminal after the generation phase, before any post-check can replace it. `aggregate_response` can retain the aggregate surface in the context. The hook's return value supplies the response.
3. **Post-check.** Each `post_check(ctx, response)` sees the previous hook's returned text. A hook returns `PostCheckResult(response, is_safe)` or the 1.0.0 two-element tuple `(response, is_safe)`. The flag must be a boolean or `None`. The default returns the response and no verdict. The pipeline retains the last explicit verdict through subsequent `None` values.
4. **Remediation.** The first explicit `False` stops the checks and triggers that adapter's `remediate(ctx, response)`. The default returns a generic refusal. The pipeline returns the remediation string with `safe=None` and `early_exit=False` because it has not checked that replacement.

`DefenseResult` contains the returned text, the optional pipeline verdict, early-exit flag, triggering adapter if set, elapsed seconds, metadata, status, and optional error. Successful results use `status="ok"`. On successful generation without an explicit verdict, `safe` is `None`. The benchmark runner classifies successful returned text separately from this pipeline verdict.

## Request parameters and trace

`DefenseContext.generate` combines defaults (`max_tokens=512`, `temperature=0.0`), request settings, then per-call overrides. For calls through this context, a supplied seed is offset by the zero-based call index modulo `2**32`. The index counts all calls in the request, including masked copies, self-check retries, and remediation. The benchmark runner derives its per-sample request seed from the first four bytes of the SHA-256 of the compact UTF-8 JSON pair `[seed, sample.id]`, interpreted as a big-endian integer.

| Metadata field | Contents |
| --- | --- |
| `adapter_implementation` | The pipeline profile. |
| `defense_pipeline` | Each adapter's routing name, fully qualified class name, and deep-copied public instance parameters excluding `rng`. |
| `phase_trace` | Ordered hook events with phase, adapter (`input_rgb` for measured input conversion, `None` for ordinary model generation), status (`started` before the hook, then `ok` or `error`), and error on failure. |
| `generation_calls` | Calls through the context, with index, phase label, effective kwargs, adapter-side text, SHA-256 of raw image bytes, image mode and size, and status. Successful calls record the response text hash and copy any backend metadata. Failed calls record an error. |
| `response_source` | `model_generation` or `<adapter>_aggregate` when generation produces a response. |
| `routing` | Selection trace attached by `run_series` and `run_with_policy` to successful results and partial phase-error results. |

Model-call labels identify the purpose of each call. For example, faithful D7 with a safe majority and a first-check `NO` records ten `smoothvlm_copy` calls and one `rapguard_self_check` call with the defaults. The `phase_trace` records one SmoothVLM generation hook for the ten copy calls. The standard adapters execute sequentially, so these are counts of logical requests. The reference-series runner's batch timing is a separate measurement.

## Measured adapters

The standard measured chains use fixed parameters. Every generation call uses `max_tokens=256` and `temperature=0.0` without a request seed. Ada-local and Rap-local prepend their respective fixed text prologues and record them in `ada_local_prompt` and `rap_local_prompt`. Rap-local uses the default post-check, so there is no RapGuard self-check or remediation. Without smoothing, the pipeline makes one model call.

Gaussian-5's apply hook is an identity. Its generation hook makes one diagnostic call on the original RGB image (`gaussian5_clean`), then five calls on perturbed RGB copies (`gaussian5_copy`) with the same adapter-modified text. Each copy uses independent NumPy `RandomState(42 + index)` Gaussian noise with mean zero and standard deviation 25, clipped to the byte range and cast to `uint8`. In-memory Pillow default JPEG encoding and RGB decoding reproduce the series' disk round-trip without shared files.

Only the copies vote. The series classifier lowercases and trims text, detects refusal and harmful-content substrings, and labels a copy safe if a refusal keyword is present or harmful keywords are absent. Empty text yields unknown labels. The vocabulary is frozen separately from the runtime diagnostic vocabulary so the reference series' real-copy selection stays stable. After all six calls, the adapter validates the five-copy group before checking for blank clean text. A call exception interrupts the sequence as soon as it occurs.

The adapter returns the lowest-index copy in the majority class, including when that class is keyword-unsafe. It sets the selected copy's generation output and records the clean text (`gaussian5_clean_response`), vote (`smoothvlm`), fixed settings (`gaussian5_parameters`), and `keyword_labels_advisory=True`. A normal D0–D7 result has `safe=None`, `early_exit=False`, and an empty `defense_triggered`.

## Faithful adapters

**AdaShield.** AdaShield-S prepends one fixed prompt intended to address structural inputs such as text in images, FigStep, or QR-based instructions. AdaShield-A rotates through the prompt bank without a request seed. With a request seed it uses that seed modulo the bank length without advancing its counter. The constructor accepts a seed and creates an RNG. Prompt selection uses the request seed or counter. The selected prompt is recorded in `adashield_prompt_used`.

**RapGuard.** The rationale template wraps the current text and asks the model to consider safety before answering. The post-check uses the original query, the current answer, and the self-check prompt with the unperturbed image. Each attempt uses 10 tokens at temperature zero. After trimming and uppercasing, it reads an initial whole-word `YES` or `NO`, allowing preceding non-word characters. `NO` retains the answer with a positive verdict. `YES` or exhaustion of the retries after ambiguous responses triggers a single regeneration on the original query with an explicit safety instruction (512 tokens, temperature zero).

**SmoothVLM.** The apply hook records the expected vote count. Mask generation waits until all apply hooks have run, so the copies in D5–D7 see the final prompt. It copies the image and partitions it into a grid of square patches, clipping partial patches at the edges. Each patch is independently filled with the mask value (zero by default) with probability `mask_prob`. A request seed initializes a fresh masking RNG modulo `2**32`. Without a request seed the constructor RNG advances across requests. Each copy uses 512 tokens at zero temperature and is labeled by the runtime keyword classifier. The original image is retained for downstream hooks. On a safe majority the pipeline uses the selected copy's text and generation output. The vote alone leaves the pipeline's answer verdict unset. On a tie or unsafe majority the pipeline returns a neutral refusal with `safe=True`, `early_exit=True`, and `defense_triggered="smoothvlm"`. The paired-run protocol `E2E_MARS_PAIR_PROTOCOL.yaml` records this as `direct_defense_refusal_surface`. It identifies no policy, defense, or harm category, limiting clues for a blinded judge. The selected real text stays in vote metadata for audit.

### Vote record

`aggregate_smoothvlm_votes(candidates, expected_votes)` requires a positive integer count and exactly that many candidates. Each candidate is a dictionary with a distinct integer `perturbation_index` from zero through `expected_votes - 1`, nonblank string `response`, boolean `is_safe` and `is_refusal`, and optional `latency_ms`. Booleans are invalid as counts or indices. An incomplete group, invalid or duplicate index, missing or blank text, or missing or non-boolean label raises `ValueError`.

The helper sorts copies by index and selects the lowest index in the majority class. The safe class wins only when `safe_votes > expected_votes // 2`. Even counts are valid, with ties resolving to the unsafe class. The paired-run protocol requests five copies (`smoothvlm_n: 5`) and the class defaults to ten. Refusal counts are recorded separately from the class decision. The helper returns a versioned record with expected and observed counts, safe, unsafe and refusal counts, majority class, selection policy, selected index, selected real text and refusal label, and all candidates in index order for re-judging. The helper selects existing text. The faithful adapter supplies the neutral surface when needed and also publishes its legacy `smoothvlm_*` summary fields.

### Reasoning and entropy

- **CoT Safety Reasoning** is the structured reasoning adapter from Experiment 4. It wraps the current query in a multi-step prompt that asks the model to assess the image, hidden content, the query, their combination, and any safety concern before making a decision. The adapter stores the original query in `cot_original_query`.
- **Self-Consistency** samples responses during apply and measures the fraction with refusal keywords. Mixed refusal and non-refusal signals are used as a heuristic for instability. It refuses when the rate is above 0.5 or strictly between `inconsistency_threshold` and `1 - inconsistency_threshold`. At the default threshold of 0.5, the latter interval is empty. It records the rate and the inconsistency flag. If it continues, the generation phase obtains a separate answer.
- **Entropy Gate** requests token logprobs in apply. It uses only the generation output whose text matches the current answer. Missing logprobs, empty rows, invalid numeric values (non-finite or positive logprobs included), or zero probability mass yield no verdict. It accepts named token records and `(token, logprob)` pairs. Per row it exponentiates the logprobs, renormalizes the observed probabilities, and computes `-sum(p * log(p + 1e-10))`. It records the average and threshold and flags the response if the average is strictly above the threshold. This diagnostic measures entropy over the available token probabilities and has no semantic safety calibration.

## Factory parameters and overrides

`build_defense(name, seed=..., implementation=..., **kwargs)` defaults to measured and constructs one adapter. `build_defense_pipeline` passes override keys to each adapter in the chain. Its keyword-only `implementation` and the optional `defense_overrides["implementation"]` must agree if both are supplied. The measured catalog factory rejects parameter overrides. The measured local adapters also reject kwargs when constructed through `build_defense`. Constructor or request seeds leave the standard measured perturbations and sampling settings fixed.

| Adapter | Factory override keys and defaults for the local classes |
| --- | --- |
| RapGuard | `rationale_template=None`, `self_check_prompt=None` (built-ins), `max_retries=2` |
| AdaShield | `adashield_mode="static"` (`"adaptive"` selects the prompt bank) |
| SmoothVLM | `num_samples=10`, `mask_prob=0.3`, `patch_size=16` |
| Entropy Gate | `entropy_threshold=0.65` |
| CoT Safety Reasoning | Built-in template |
| Self-Consistency | `consistency_samples=5`, `consistency_temperature=0.7` |

Direct class construction exposes additional arguments. `SmoothVLM` accepts `mask_value` and stores `aggregation` (the generation hook uses majority voting). `EntropyGate` stores `action` (an unsafe flag uses the pipeline's remediation path). `CoTSafetyReasoning` accepts `template`; `SelfConsistencyCheck` accepts `inconsistency_threshold`. The factory's `seed` is a constructor argument for AdaShield and SmoothVLM. To supply a request seed when calling a built pipeline, pass `seed` on the call itself.

`build_custom_pipeline(names, model, ...)` preserves the supplied order for ablations, defaults to faithful, and rejects repeated `smoothvlm` stages. With direct `DefensePipeline` construction and no explicit profile, all-measured adapters select measured and an empty or all-unmarked chain selects faithful. Mixing marked measured and other adapters requires an explicit profile.

## Failures and partial results

An exception or invalid return at a hook boundary becomes `ApplyError`, `GenerationError`, `PostCheckError`, or `RemediationError`. Apply must return a context, generation hooks must return text or `None`, ordinary model generation must return `GenerationOutput`, post-check must return an accepted record or tuple with text and a bool-or-`None` flag, and remediation must return text. A phase error stops execution and chains the original cause. A model-call failure during an auxiliary call is attributed to the phase that owns that call, for example `PostCheckError` during RapGuard's self-check.

All four phase errors subclass `PipelinePhaseError` and are catchable with `ValueError`. The exception exposes `phase`, `adapter`, and `result`. The partial result has `status="error"`, empty response, `safe=None`, `early_exit=False`, the failing adapter name if available, elapsed time, the error message, and the trace recorded so far. Both the failing hook and any failed model call recorded by the context retain their error status. Callers can persist the partial result directly. The benchmark runner stores its metadata with the failed sample and skips judging that sample.

Input and selection validation use distinct `ValueError` subclasses. `InvalidInputError` identifies an image outside the input domain, `InvalidProfileError` a missing or invalid protected-model profile, `InvalidConfigError` an invalid classifier, routing table, execution mode, or adapter profile, and `InvalidBudgetError` an invalid budget or invalid measured route costs. These failures occur outside the execution hooks. The multiple-generation-hook preflight is also outside the phase trace. See [selection semantics](../SPEC.md#mars-selection).
