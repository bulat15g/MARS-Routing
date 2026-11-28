# MARS: Multimodal Adaptive Routing Shield

MARS selects a defense route for an image based on image features and the
multimodal language model's profile. Use the Python library to evaluate routing
policies, fit classifiers offline, and record experiment traces.

## Install and run on CPU

Use Python 3.10 or newer. Run these commands from the repository root or
extracted source distribution.

```sh
python3 -m pip install .
mars-routing-demo
```

The demo prints a routing table and writes `results/demo_results.json` by default.
It uses synthetic images to show route selection without model inference.
See the [demo guide](docs/tools.md#routing-demo) for checkout commands and output details.

## Route an image

Try the [design example](docs/routing.md#selection-order-and-errors), load a
[fitted tree](docs/policies.md#saved-policy-execution), or use the
[bundled series policy](docs/policies.md#archived-series).

## Package and optional backends

The `requirements*.txt` files and `scripts/install.sh` support the historical
research environment, and the [package extras](docs/architecture.md#dependency-boundaries)
are the recommended way to install optional dependencies for this release.

Check the installed version with
`python3 -c 'import importlib.metadata; print(importlib.metadata.version("mars-routing"))'`.

## Guides

| What you want to do | Where to start |
|---|---|
| Find public modules and result records | [Architecture](docs/architecture.md) |
| Select a route or evaluate a policy | [Routing](docs/routing.md), [saved policies and evaluation](docs/policies.md) |
| Fit a classifier offline | [Calibration](docs/calibration.md) |
| Work with defenses and benchmark data | [Defense adapters](docs/defenses.md), [benchmark inputs](docs/benchmark-inputs.md) |
| Run experiments, resume checkpoints, and interpret results | [Execution](docs/execution.md), [configuration](docs/configuration.md), [metrics](docs/metrics.md) |
| Run demos, calibration commands, and archive checks | [Tools](docs/tools.md) |

## Tests and evidence

See the [CPU test guide](tests/README.md) for commands and test inputs,
[PROVENANCE](PROVENANCE.md#historical-evidence) for recorded results and their
scope, and the [scientific specification](SPEC.md) (in Russian) for the contracts.

See the [changelog](CHANGELOG.md) for release changes and API migration,
[CITATION.cff](CITATION.cff) for citation details, and
[Responsible use](RESPONSIBLE-USE.md) for evaluation boundaries.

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
