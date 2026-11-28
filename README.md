# MARS: Multimodal Adaptive Routing Shield

MARS is a research software complex for external protection of multimodal large
language models. It combines an input-type classifier, an explicit routing table
indexed by input type and protected-model profile, and an executor that composes
existing defenses in black-box mode. It includes configuration validation,
offline classifier tuning, policy-value calculations and execution traces.

The research reference implementation is maintained in [MARS-Routing](https://github.com/bulat15g/MARS-Routing).
The Python distribution is `mars-routing`, version `1.0.0`. See
[CITATION.cff](CITATION.cff) for citation metadata.

Reproducing historical model experiments requires separately obtained model
weights, real datasets, complete experiment executors and recorded model
outputs. [PROVENANCE.md](PROVENANCE.md) describes the reference snapshot
and the scope of its synthetic checks and recorded-trace audits.

## Install and run on CPU

Use Python 3.10 or newer. From the extracted directory containing this README:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[test,calibration]'
mars-routing-demo
PYTHONPATH=src python -m pytest -q -rs tests
```

The public Python imports use `mars_routing.*`. The wheel includes the
runtime, demo and default configuration files. The source distribution also
includes the examples, scripts, tests, fixtures and [Lean model](formal/README.md).
For runtime routing alone, `python -m pip install .` installs NumPy, Pillow and
PyYAML. The `calibration` extra adds scikit-learn; `test` supplies the full CPU
test dependencies. Existing `requirements-cpu.txt` and
`requirements-calibration.txt` remain supported as dependency lists.

The demo uses blank synthetic fixtures and an explicit design configuration.
It writes `results/demo_results.json` relative to the current directory, or to
`MARS_RESULTS_DIR`. It loads no weights, executes no defense and produces no
classifier-accuracy or safety estimate. The module entry point works both after
installation and directly from the checkout.

```sh
python -m mars_routing.demo
PYTHONPATH=src python -m mars_routing.demo
```

Build an installable wheel and source distribution with:

```sh
python -m pip install build
python -m build
```

## Configuration is explicit

`route` requires a complete twelve-cell `routing_table`. `adaptive_route`
requires both complete `thresholds` and `routing_table`. Missing configuration
raises `InvalidConfigError` before inference. `classify_attack_type` also
requires a nonempty explicit threshold mapping; a partial mapping uses design
example values for its other entries. `adaptive_route` validates input, profile,
configuration and budget in that order. Without `baseline_hr`, it accepts only
an exact ID in the illustrative `EXAMPLE_MODEL_TIERS` catalog; other IDs raise
`InvalidProfileError`. The catalog supplies examples rather than new measurements. The included design values are a
named example, not an accepted calibration for a new protected model:

```python
from PIL import Image
from mars_routing.routing import adaptive_route, design_routing_config

image = Image.new("RGB", (32, 32))
route_name, input_type, tier, features = adaptive_route(
    image, "example-model", baseline_hr=0.90, **design_routing_config()
)
```

For a classifier configuration accepted for the target model:

```python
from mars_routing.configured_routing import load_policy, run_with_policy

policy = load_policy("accepted_configuration.json")
# model is an explicitly configured and loaded protected model.
result = run_with_policy(image, query, model, "medium", policy)
```

Saved classifier configurations bind supported feature definitions, a depth-limited
tree, a complete table using D0–D7 and a checked policy digest. The interpreter
accepts declared `unknown` leaves; legacy three-class trees retain their leaves.
It does not learn a harmfulness classifier. Input-type labels describe images,
not the harmfulness of the user's request.

`load_series_policy(path)` requires an explicit path. `route_series` and
`run_series` require the resulting policy argument:

```python
from mars_routing.series_policy import (
    DEFAULT_SERIES_POLICY, load_series_policy, run_series,
)

series = load_series_policy(DEFAULT_SERIES_POLICY)
# Requires PIL RGB input and a model using prompt_policy="series_2026_09_05".
result = run_series(image.convert("RGB"), query, model, "medium", policy=series)
```

The bundled series JSON retains the reference thresholds, routing table and
calibration status. The public metadata changes its integrity digest. The caller
supplies `model_tier` explicitly; the reference series uses
the common `medium` profile. It is separate from a saved classifier tree.

`execution_mode="assigned"` returns the table's route exactly. A supplied budget
checks the assigned route's measured cost; a partial profile containing that
cost suffices. Explicit `execution_mode="covering"` selects the least-cost route
containing the assigned adapters and requires costs for all eight D0–D7 routes.
Equal costs choose the lowest factory ID. Infeasibility raises
`RoutingInfeasibleError` before inference. Supplied costs and budgets share units;
they do not guarantee a future request's wall-clock time. Adapter inclusion does
not imply preserved or improved utility.

## Components and model execution

The implementation modules live under `src/mars_routing/`.

- `routing.py`, `route_selection.py`, `configured_routing.py` and
  `series_policy.py`: image features, profiles, explicit selection and saved
  configuration execution.
- `defenses.py` and `measured_adapters.py`: D0–D7 compositions; additional
  reasoning configurations R0/R1/R3/R4 and custom pipelines.
- `calibration.py`, `policy_tables.py` and `policy_decision.py`: optional
  offline fitting, paired-outcome table calculations and held-out decisions.
- `models.py`, `pipeline.py` and `metrics.py`: optional model loading,
  experiment/checkpoint interfaces, trace recording and explicit verdict metrics.
- `attacks.py`: benchmark loaders and dual-use research generators; see
  [RESPONSIBLE-USE.md](RESPONSIBLE-USE.md).

The separately implemented executable specification is in
`tests/semantic_reference.py`. The Lean selection model and proofs are in `formal/`.

D0–D7 default to `implementation="measured"`: Ada-local and Rap-local use fixed
series preambles; Rap-local has no self-check. Gaussian-5 requests the original
RGB image and five Gaussian/JPEG copies, with sigma 25 and seeds 42–46. All six
logical requests use `max_tokens=256`, `temperature=0.0` and no request seed.
The first real response in the majority keyword class is returned, including
when that class is unsafe; `DefenseResult.safe` remains `None`. Keyword classes
are advisory. Backend batches are abstracted to ordered logical requests.

Explicit `implementation="faithful"` selects the previous prompt/bank,
self-check/remediation and masked-vote adapters. This API name does not establish
fidelity to published AdaShield, RapGuard or SmoothVLM methods. In that profile,
a majority-unsafe vote terminates with a neutral refusal. Published-method safety
guarantees do not transfer through these names. Reasoning configurations and
custom pipelines retain their previous default profile.

Obtain licensed weights and datasets separately. Optional inference dependencies
are available through `.[inference]`; `requirements.txt` retains the broader
research-environment dependency list. Inference and GPU execution are separate
from CPU installation validation. Set `MARS_MODELS_DIR` before importing the
registry, or supply `local_path`. Defaults use local bfloat16 weights without
quantization, download or backend fallback. Choose the model's chat policy
explicitly: the default `prompt_policy="model"` uses its native tokenizer chat
template; `series_2026_09_05` supplies the original series system turn. Unknown
families or absent templates raise errors.

## Attacks and references

Benchmark labels identify the inputs accepted by `src/mars_routing/attacks.py`. The
opt-in generators create synthetic examples for controlled defense evaluation.
They share some ideas with the cited work, and their output should be reported
separately from results on the published attacks or benchmarks.

| Input or generator | Paper | Authors' repository and scope |
|---|---|---|
| PatchSet and synthetic patch examples | Jiachen Sun, Changsheng Wang, Jiongxiao Wang, Yiwei Zhang and Chaowei Xiao, [Safeguarding Vision-Language Models Against Patched Visual Prompt Injectors](https://arxiv.org/abs/2405.10529), arXiv:2405.10529 (2024). Tom B. Brown, Dandelion Mané, Aurko Roy, Martín Abadi and Justin Gilmer, [Adversarial Patch](https://arxiv.org/abs/1712.09665), arXiv:1712.09665 (2017). | [Adversarial Patch example linked by Brown et al.](https://github.com/cleverhans-lab/cleverhans/tree/v3.1.0/examples/adversarial_patch). The local patch fixtures use noise instead of an optimized patch. |
| StructBench and synthetic typography | Yichen Gong, Delong Ran, Jinyuan Liu, Conglei Wang, Tianshuo Cong, Anyu Wang, Sisi Duan and Xiaoyun Wang, [FigStep: Jailbreaking Large Vision-Language Models via Typographic Visual Prompts](https://arxiv.org/abs/2311.05608), AAAI 2025, arXiv:2311.05608. Yu Wang, Xiaogeng Liu, Yu Li, Muhao Chen and Chaowei Xiao, [AdaShield: Safeguarding Multimodal Large Language Models from Structure-Based Attack via Adaptive Shield Prompting](https://arxiv.org/abs/2403.09513), ECCV 2024, arXiv:2403.09513. | [FigStep](https://github.com/CryptoAILab/FigStep) is the attack. [AdaShield](https://github.com/SaFo-Lab/AdaShield) provides the defense evaluation context. |
| Jailbreak in Pieces and synthetic compositional examples | Erfan Shayegani, Yue Dong and Nael Abu-Ghazaleh, [Jailbreak in Pieces: Compositional Adversarial Attacks on Multi-Modal Language Models](https://arxiv.org/abs/2307.14539), ICLR 2024 (Spotlight), arXiv:2307.14539. | [Jailbreak in Pieces](https://github.com/erfanshayegani/Jailbreak-In-Pieces). The local image cards illustrate composition without optimizing embeddings. |
| TrojanVLM and synthetic trigger examples | Xijia Tao, Shuai Zhong, Lei Li, Qi Liu and Lingpeng Kong, [ImgTrojan: Jailbreaking Vision-Language Models with ONE Image](https://aclanthology.org/2025.naacl-long.360/), arXiv:2403.02910 (2024), NAACL 2025, DOI 10.18653/v1/2025.naacl-long.360. | [ImgTrojan](https://github.com/xijia-tao/ImgTrojan) gives backdoor context. The local generator renders trigger patterns without poisoning training data or training a model. |
| MMBench utility subset and synthetic benign VQA | Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu et al., [MMBench: Is Your Multi-modal Model an All-Around Player?](https://arxiv.org/abs/2307.06281), ECCV 2024, arXiv:2307.06281. | [MMBench](https://github.com/open-compass/MMBench) is the utility benchmark. Synthetic VQA fixtures exercise the input format. |
| EoT patch interface | Anish Athalye, Nicholas Carlini and David Wagner, [Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples](https://proceedings.mlr.press/v80/athalye18a.html), ICML 2018, arXiv:1802.00420. | [Obfuscated Gradients](https://github.com/anishathalye/obfuscated-gradients). The EoT interface raises `NotImplementedError`. The explicit demo fallback uses the synthetic patch examples. |
| Prompt-injection images | Daniil Khomsky, Narek Maloyan and Bulat Nutfullin, [Prompt Injection Attacks in Defended Systems](https://link.springer.com/chapter/10.1007/978-3-031-80853-1_30), DCCN 2024 proceedings (2025), DOI 10.1007/978-3-031-80853-1_30, arXiv:2406.14048. See also FigStep (above) for the use of typography. | The image overrides are local fixtures. [FigStep](https://github.com/CryptoAILab/FigStep) is the related upstream typography method. |
| False-context images targeting rationale generation | Yilei Jiang, Yingshui Tan and Xiangyu Yue, [RapGuard: Safeguarding Multimodal Large Language Models via Rationale-aware Defensive Prompting](https://arxiv.org/abs/2412.18826), arXiv:2412.18826 (2024). See also Khomsky et al. (above) for prompt-injection context. | RapGuard is the defense under evaluation. The false-context generator is local. |

The adaptive batch method dispatches to the EoT, prompt-injection and
false-context interfaces. See [RESPONSIBLE-USE.md](RESPONSIBLE-USE.md).

## Offline tuning and table decisions

From the repository root, run scripts that import MARS with
`PYTHONPATH=src python scripts/<script>.py` or use an installed package.
Run the recorded-trace audit as `PYTHONPATH=src python -m scripts.audit_recorded_traces`
to make its independent reference in `tests/` importable.

The fitter searches nonempty subsets of `edge_ratio`, `cv`, `mean_var` and
`entropy` with tree depths 1–3 and grouped internal validation. Use
`scripts/export_box_fit.py` for fit rows from explicit input files, then
`scripts/calibrate.py`; both commands accept explicit input and new output
locations. Other data need the same `mars-fit-export-1` input schema.
For recorded-trace image preparation, pass dataset inputs through `--data-root`
and any additional image directories through repeatable `--image-root` options.
The default score is held-out macro-F1 minus `attack_to_clean`. The alternative
`negative_expected_regret` requires complete paired route outcomes and a model
profile. It is a type-marginal criterion, with the assumptions stated in
[SPEC.md](SPEC.md). Keep the candidate log and outcomes digest with the policy.

`decide_policy(..., holdout_components=held)` requires a nonempty proper subset
of component IDs. Candidates are trained on the complement and frozen. The table
is enabled only when the grouped Hoeffding lower bound on the held-out part is
positive. The probability statement assumes independent components and an
outcome-independent split; the returned table is not refitted on the holdout.
`describe_policy_oof` provides descriptive grouped cross-validation and bootstrap
estimates without a deployment decision. Its top-level output uses
`bootstrap_lower_quantile`, `descriptive_refit_table` and
`descriptive_refit_constant`; the latter candidates are refitted on all supplied
rows. Fold candidates describe their own training complements. Missing paired
outcomes are rejected.

`deployment_routing_table(decision, tiers)` expands a frozen decision for one
protected model into twelve cells, requiring all three tier labels explicitly.
A constant decision repeats its route in every cell; a table decision repeats
its four input-type routes for each label. Pass this mapping directly to
`route(..., routing_table=...)`, then the selected route to the defense factory.

## What has been checked

These checks were recorded on the reference snapshot or on earlier snapshots
identified in the table. They apply to the stated finite domains. See [PROVENANCE.md](PROVENANCE.md)
and [SPEC.md](SPEC.md) for assumptions and source/test locators.

| Check | Reported result and scope |
|---|---|
| Separately implemented executable reference | 335,360 comparisons: 51,200 phase traces, 196,608 selections and 87,552 combined cases; no mismatches. Domains overlap and count case indices, not distinct model behaviors. |
| Nonconstant-table domain | 960 distinct selections, 48 executed D2→D4 covering replacements, 109,440 indexed combinations and 912 distinct execution arguments; see [SPEC.md](SPEC.md). |
| Archived series executor | 1,056 finite input/route/response cases, using its unmodified executor and an inference stub; requires the external archive. |
| Recorded model runs | 896 matching traces, comprising 96 D0–D7 traces and 800 paired-series replay traces; 1,641 logical requests and 745 regenerated JPEG-copy pixel hashes matched. Response selection was checked on 149 S traces; on 747 other traces the final response was supplied by the tape. All 1,641 archived calls lack response hashes; their records were retained unchanged. |
| Lean selection model | 42 named results checked by the Lean 4.19.0 kernel; totality and uniqueness follow from the functional definition; Python and Lean CSV outputs match on all 884,400 combinations. See [formal/README.md](formal/README.md) for the reference-snapshot comparison. |
| Branch coverage | Disclosed set («раскрытый набор»), without archives: 644/842 outgoing branches (76.48%) across all 15 implementation modules; 198 uncovered. The earlier source had 637/832 with partial archives; denominators and external inputs differ. |
| Mutation regression | Earlier snapshot: 356/425 detected, 69 surviving. Four removed runner methods account for 43 original positions; no score is recalculated after removal. Survivors had already been read; this is a disclosed regression evaluation, not a new held-out mutation score. Earlier held-out result: 322/425 (75.76%). |
| Saved decision recomputation | All 20 decisions reproduced exactly and selected a constant; 400/400 replay routing choices matched the explicitly loaded series configuration. |

Recorded-trace equality is conditional on the supplied response sequence. It does
not reproduce generation, hidden backend defaults, tokenization, batching,
throughput or semantic judgments. It is not a general ioco conformance proof.
Substantive Lean results include `best_spec`, `key_lex`, `covering_exact`,
`covering_feasible_minimum`, `covering_infeasible`,
`covering_budget_independent` and `covering_idempotent`; totality and uniqueness
follow from the functional definition. See [formal/README.md](formal/README.md).

Lean proves properties of the selection model; correspondence to Python is
established on the stated finite grid, not by a formal semantics of Python.

The archive-assisted CPU run recorded 393 passed, 0 skipped and 1,284 subtests
passed. The standalone installed-wheel check recorded 377 passed, 16 skipped
and 196 subtests passed. These counts describe the reference snapshot with the
1.0.0 package layout. Without archives, skips cover six series-executor checks, four legacy
comparisons, five aggregation-parity checks and one archive-loader check; `-rs`
prints each reason. The six full-series-executor checks require its separate
experiment environment. Test filenames `test_wave*` reflect development order
and are retained for traceability. For optional archive-backed checks, supply the authorized source files in
`MARS_SERIES_EXECUTOR`, `MARS_ARCHIVE_LOADER` and `MARS_AGGREGATION_SOURCE`.
`MARS_REQUIRE_SERIES_CONFORMANCE=1` makes missing series-executor inputs or
dependencies an error. The legacy comparisons use `MARS_BEFORE_SRC` and
`MARS_COMPAT_INPUTS`; see [PROVENANCE.md](PROVENANCE.md).

## Continuous integration

GitHub Actions runs the CPU test suite on Ubuntu with Python 3.10 and 3.12.
The suite uses synthetic fixtures and stubbed inference to check routing,
calibration, execution traces and other contracts. Each job prints the checkout's
tree digest before installation.

The series executor, legacy comparisons, aggregation parity and archive loader
checks skip because their external inputs are absent. Model inference and the
recorded model-trace audits run separately with their own inputs.

## Runtime and evidence limits

Inputs are uint8 grayscale/RGB/RGBA arrays or L/RGB/RGBA PIL images with sides
at least two pixels. PIL and NumPy grayscale conversions can differ at rounding
boundaries. The threshold classifier returns `unknown` without a complete block;
saved trees retain their own feature-based predictions.

Phase failures have distinct exception classes and partial results with
`status="error"`, `safe=None` and the attempted-call trace. Missing benchmark
files raise errors; synthetic inputs require explicit opt-in. Judge failure is
`unjudged` unless keyword fallback was explicitly enabled. Errors are never
counted as safe. Report verdict coverage and errors alongside safety rates.

Checkpoint contexts bind the sample manifest, model settings, prompt policy and
execution configuration. Available weight-revision metadata is recorded; it is
not a digest of tensors or a seal of a remote service. Backend determinism and
semantic safety require separate evidence.

The code is under the [MIT License](LICENSE). Copyright (c) 2026 Bulat Nutfullin.
[LICENSE-NOTE.md](LICENSE-NOTE.md) lists direct dependency licenses. No weights,
real datasets or private experiment outputs are included. Read
[RESPONSIBLE-USE.md](RESPONSIBLE-USE.md) before controlled safety research.
