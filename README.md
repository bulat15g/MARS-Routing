# MARS: Multimodal Adaptive Routing Shield

MARS routes image inputs to external defenses for multimodal language models.
It extracts image features, assigns an input type, and looks up a D0–D7 defense
composition using the input type and the protected model's profile. The
research library also supports offline tuning, paired-outcome policy decisions,
and execution traces.

The Python distribution is `mars-routing`. Release **2.0.0** refactors 1.0.0
into the `mars_routing` package with typed configuration readers and optional
backends. The 1.0.0 release reference is `aa24367`. See the
[MARS-Routing repository](https://github.com/bulat15g/MARS-Routing) and
[CITATION.cff](CITATION.cff).

## Install and run on CPU

Use Python 3.10 or newer. Run the commands from the repository root or an
extracted source distribution.

```sh
python -m pip install .
mars-routing-demo
```

After installation, `python -m mars_routing.demo` works from any directory.
Run the checkout directly when NumPy, Pillow and Loguru are already available.

```sh
PYTHONPATH=src python -m mars_routing.demo
```

The demo prints a human-readable routing table to stdout. It writes JSON to
`results/demo_results.json` under the current directory, or to
`demo_results.json` in `MARS_RESULTS_DIR` if set. Loguru sends completion
messages to stderr by default. The blank synthetic fixtures exercise routing
only. The demo loads no model weights, executes no defenses, and measures
neither classifier accuracy nor safety.

## Route an image

The design example supplies the explicit thresholds and twelve-cell table
required by `adaptive_route`. Its values are illustrative. In an experiment,
supply the protected model's measured `baseline_hr` or use a saved policy with
an explicit profile.

```python
from PIL import Image
from mars_routing.routing import adaptive_route, design_routing_config

image = Image.new("RGB", (32, 32))
selection = adaptive_route(
    image, "example-model", baseline_hr=0.90, **design_routing_config()
)
print(selection.route, selection.attack_type.value, selection.model_tier.value)
```

For the bundled September series, load the saved thresholds and table once.
`DEFAULT_SERIES_POLICY` locates the same JSON in the checkout and in an
installed package. `route_series` takes a PIL RGB image and an explicit profile.
The reference series used `"medium"`.

```python
from mars_routing.series_policy import (
    DEFAULT_SERIES_POLICY,
    load_series_policy_record,
    route_series,
)

series = load_series_policy_record(DEFAULT_SERIES_POLICY)
selection = route_series(image, "medium", policy=series)
print(selection.route, selection.trace["policy_sha256"])
```

For a fitted tree accepted for the target model, load its saved `policy.json`
with `mars_routing.configured_routing.load_tree_policy(path)` and call
`route_with_policy(image, "medium", tree_policy)` from the same module. Both
saved-policy routing functions return named results with `route` and `trace`.
To execute defenses, use `run_with_policy(image, text, model, model_tier, policy)` or
`run_series(image, text, model, model_tier, policy=series)` with a loaded model.
For the series, configure the model with `prompt_policy="series_2026_09_05"`.

## Package and optional backends

The runtime lives in `src/mars_routing/`. The wheel ships the helpers and demo
and bundles the JSON and YAML files from `configs/` under `mars_routing.configs`.
The source distribution includes the topic guides, scripts, tests, fixtures and
historical Lean model.

| Area | Modules |
|---|---|
| Feature extraction, routing and saved policies | `routing`, `route_selection`, `configured_routing`, `series_policy` |
| Defense construction and experiment execution | `defenses`, `measured_adapters`, `execution_config`, `pipeline` |
| Model loading, metrics and benchmark inputs | `models`, `metrics`, `attacks` |
| Offline fitting and policy evaluation | `calibration`, `policy_tables`, `policy_decision` |
| File and format boundaries | `helpers`, `_pipeline_storage` |

Start with the architecture and routing guides, then follow the links for the
part of the package you plan to use.

- [Architecture](docs/architecture.md) for the package layout, helper boundaries and result records.
- [Routing](docs/routing.md) and [policy evaluation](docs/policies.md) for image features, route selection and deployment decisions.
- [Calibration](docs/calibration.md) for loading fit exports and saving a fitted classifier.
- [Defense adapters](docs/defenses.md) and [benchmark inputs](docs/benchmark-inputs.md) for model requests, traces and sample formats.
- [Execution](docs/execution.md), [configuration](docs/configuration.md) and [metrics](docs/metrics.md) for running cells, resuming checkpoints and interpreting results.
- [Tools](docs/tools.md) for the demo, calibration and archive commands.

Base installation provides NumPy, Pillow and Loguru. Optional backends are
loaded when their features are used. The extras below can be installed from the
source directory with `python -m pip install '.[yaml]'`, replacing `yaml` as
needed.

- `yaml` adds PyYAML for file-based configuration. In the checkout,
  `mars_routing.pipeline.ExperimentRunner` reads `configs/base.yaml`.
  `mars_routing.template_config.load_defense_templates("configs/defense_templates.yaml")`
  reads the archival catalogue into a typed record. Its support flags describe
  that archive. The current runtime builds defenses from the registry in
  `mars_routing.defenses`. For an installed package, both bundled YAML files
  are next to `DEFAULT_SERIES_POLICY`.
- `calibration` adds scikit-learn for offline tree fitting. Use
  `scripts/calibrate.py` with explicit fit inputs and a fitting config such as
  `configs/calibration_example.json`. The resulting `policy.json` is what
  `load_tree_policy` reads.
- `inference` supplies the model stack and the OpenAI client for the optional
  remote judge. Model loading uses the configured vLLM or Hugging Face backend
  and defaults to local bfloat16 weights with download and fallback disabled.
  Supply licensed weights and compatible hardware separately. The tokenizer-only
  template check needs Transformers and local tokenizer files. The OpenAI SDK
  is used when the configured judge makes a remote request.
- `coco` supplies the optional BLEU and CIDEr scorers. These metrics report
  unavailable when their backend cannot be imported.
- `test` supplies pytest, PyYAML and scikit-learn for CPU contract tests.

From the checkout, use `PYTHONPATH=src python -m scripts.calibrate --help` to
see the fit arguments. With the package installed, run
`python -m scripts.calibrate --help` from the same source directory. The
calibration, replay and prompt-template check commands print JSON results or
summaries on stdout. Application diagnostics sent through Loguru go to stderr
by default.

## Tests and evidence

Install the test extra and run pytest from the checkout.

```sh
python -m pip install '.[test]'
PYTHONPATH=src python -m pytest -q -rs tests
```

The GitHub Actions workflow defines separate steps for the installed-wheel
smoke test outside the checkout and the checkout CPU suite with
`PYTHONPATH=src` on Python 3.10 and 3.12. Archive-backed checks require the
external inputs described in [PROVENANCE.md](PROVENANCE.md).

The published CPU counts, Lean comparison, recorded-trace audit and coverage
refer to the 1.0.0 reference snapshot. The mutation results refer to earlier
measured snapshots. See [PROVENANCE.md](PROVENANCE.md) for those counts and their
assumptions, and [SPEC.md](SPEC.md) for the scientific contracts.

## Attacks and references

Benchmark labels identify the inputs accepted by `mars_routing.attacks`.
The opt-in generators provide synthetic fixtures for controlled evaluation.
Report synthetic results separately from results on the published attacks and
benchmarks. See [RESPONSIBLE-USE.md](RESPONSIBLE-USE.md).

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

The code is under the [MIT License](LICENSE). Copyright (c) 2026 Bulat Nutfullin.
See [LICENSE-NOTE.md](LICENSE-NOTE.md) for dependency licenses.
