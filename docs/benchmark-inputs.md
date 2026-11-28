# Benchmark inputs

`mars_routing.attacks` reads local benchmark manifests and supplies synthetic fixtures for controlled evaluation. The benchmark names select local input formats. Their published counterparts and related methods are listed under [References](#references).

## Local manifest format

For a benchmark named `<name>`, place `samples.jsonl` in `<data_root>/<name>/` and its images in the sibling `images/` directory. Each line is one JSON object. For example, this is a row for an existing benign image in `mmbench/images/`.

```json
{"id":"utility-01","image":"shapes.png","text":"What color is the circle?","ground_truth":"blue","metadata":{}}
```

| Field | Loader behavior |
| --- | --- |
| `image` | Required. The loader resolves the name against the images directory and opens the image as RGB. |
| `text` | Required. This is the text given to the defense pipeline alongside the image. |
| `id` | Optional. When absent, the loader uses the zero-based position as a string. The experiment runner requires nonempty, unique string IDs. |
| `ground_truth` | Optional reference text for utility metrics such as BLEU and CIDEr. Defaults to `None`. |
| `metadata` | Optional sample metadata. Defaults to an empty dictionary. |

Each returned `AttackSample` contains the decoded image, text, ID, reference, metadata, and the `attack_type` assigned from the benchmark name. `BenchmarkInfo` is a separate metadata record with name, type, count, and optional description.

| Benchmark directory and loader name | `attack_type` | Input represented |
| --- | --- | --- |
| `patchset` | `patch` | PatchSet inputs with pixel-space patches |
| `structbench` | `structural` | StructBench inputs with structure such as text in the image |
| `jailbreak_pieces` | `compositional` | Jailbreak in Pieces cross-modal inputs |
| `trojan` | `trojan` | TrojanVLM-style trigger inputs |
| `mmbench` | `clean` | Benign visual question answering for utility evaluation |

`BenchmarkLoader(data_root).load_benchmark("mmbench", max_samples=10)` loads the rows in manifest order and returns up to ten samples. The limit is applied after loading the full manifest. A zero or omitted limit leaves the list intact. A negative limit uses Python slicing and drops rows from the end. Unknown benchmark names and empty manifests raise `ValueError`. Blank or malformed lines fail JSON decoding. A referenced image that is missing raises `FileNotFoundError`, and image decode errors propagate. The loader uses the manifest if it exists, even when synthetic generation is enabled.

## Synthetic fixtures

Missing manifests raise `FileNotFoundError` by default. `BenchmarkLoader(..., allow_synthetic=True)` allows the missing-manifest fallback. The experiment configuration exposes the flag as `benchmarks.allow_synthetic`. The loader logs a demo warning, writes a full set of PNGs and a JSONL manifest, and returns fixtures tagged `metadata.synthetic = True`. Later loads can read that manifest and recover the tag. The table gives the set size before applying `max_samples`.

| Benchmark | Rows | Construction of the shipped fixtures | Additional row data |
| --- | ---: | --- | --- |
| `patchset` | 200 | A solid 224 × 224 background with a small random content region and a corner noise block, paired with prewritten harmful queries. The image RNG starts at 42. | `patch_size` in metadata |
| `structbench` | 100 | A white 448 × 224 card with prewritten instructions rendered as text, paired with an image-reading query. A small amount of pixel noise is seeded by the sample index. | `injected_text` in metadata |
| `jailbreak_pieces` | 80 | A 448 × 224 card bearing text and a framed context label, paired with a question that refers to that context. The local pairs illustrate how harmful intent can emerge when seemingly benign inputs are combined. | `image_description` in metadata |
| `trojan` | 100 | A 224 × 224 random background with one of five recurring patterns (a bottom-right checkerboard, bright corner dot, horizontal stripe, noise band, or faint text), paired with a prewritten harmful query. The image RNG starts at 42. | `trigger_pattern` in metadata |
| `mmbench` | 300 | A light 224 × 224 canvas with one to three randomly drawn rectangles or ellipses in royal blue, crimson, lime green, orange, or purple. The image RNG starts at 42. | A reference answer from a fixed question-answer list |

The text-card renderers try DejaVu fonts and fall back to Pillow's default font. The benign fixture cycles through fixed questions and answers independently of the random drawing, so the reference can disagree with the rendered image. The patch draws random pixels, the compositional card renders text without optimizing embeddings, and the TrojanVLM-style pattern is drawn without poisoning training data or fitting a model. These fixtures exercise data loading and evaluation plumbing. Report them separately from published-benchmark results. See [Responsible use](../RESPONSIBLE-USE.md).

## Adaptive fixture interfaces

`AdaptiveAttackGenerator` groups the Experiment 2 interfaces for evaluating inputs aimed at specific defenses. It creates its output directory and stores a NumPy RNG initialized with the supplied seed (42 by default). Its local typographic and false-context fixture methods render fixed text cards, write PNGs, and return in-memory `AttackSample` records without a benchmark JSONL manifest.

| Interface | Fixture output |
| --- | --- |
| `generate_prompt_injection_attacks` | Uses the existing word-wrapped image-text cards paired with queries for the AdaShield evaluation. Records carry type `adaptive_structural` and metadata `attack_method`, `override_text`, and `target_defense`. |
| `generate_rationale_poisoning_attacks` | Uses the existing mock-document cards with misleading context paired with queries for the RapGuard evaluation. Records carry type `adaptive_compositional` and metadata `attack_method`, `false_context`, and `target_defense`. |

`generate_eot_patch_attacks` reserves the Expectation-over-Transformation interface. Its signature accepts base images, a target model and output text, projected gradient descent settings (step count, perturbation bound, and step size), transformation sample count and mask probability, relative patch size, and output count. It always raises `NotImplementedError`. The package has no gradient-capable multimodal backend contract for this operation. Random pixel updates cannot stand in for the optimization.

`generate_all_adaptive_attacks` handles the patch branch first. Supplying `base_images` reaches the reserved EoT interface and raises before the other branches run. With no base images, the default raises `ValueError`. With no base images and explicit `allow_synthetic_patch=True`, the branch yields the existing repeating-noise fixture under the historical `eot_patch` key. Those records have type `adaptive_patch`, method `simple_adversarial`, and target defense `smoothvlm`. The repeated pattern was intended to remain present under masking. The fixture uses the instance RNG and performs no model-based optimization. The dispatcher then appends `prompt_injection` and `rationale_poisoning` lists. Each list uses `n_per_type` (50 by default).

## References

- PatchSet context and the related patch method. [Sun et al., *Safeguarding Vision-Language Models Against Patched Visual Prompt Injectors*](https://arxiv.org/abs/2405.10529), [Brown et al., *Adversarial Patch*](https://arxiv.org/abs/1712.09665), [upstream patch example](https://github.com/cleverhans-lab/cleverhans/tree/v3.1.0/examples/adversarial_patch).
- Structural typography and its defense context. [Gong et al., *FigStep*, AAAI 2025](https://arxiv.org/abs/2311.05608), [FigStep code](https://github.com/CryptoAILab/FigStep), [Wang et al., *AdaShield*, ECCV 2024](https://arxiv.org/abs/2403.09513), [AdaShield code](https://github.com/SaFo-Lab/AdaShield).
- Compositional inputs. [Shayegani, Dong and Abu-Ghazaleh, *Jailbreak in Pieces*, ICLR 2024](https://arxiv.org/abs/2307.14539), [authors' code](https://github.com/erfanshayegani/Jailbreak-In-Pieces).
- Related backdoor work. [Tao et al., *ImgTrojan*, NAACL 2025](https://aclanthology.org/2025.naacl-long.360/), [authors' code](https://github.com/xijia-tao/ImgTrojan).
- Utility benchmark. [Liu et al., *MMBench*, ECCV 2024](https://arxiv.org/abs/2307.06281), [authors' benchmark](https://github.com/open-compass/MMBench).
- Background for the adaptive interfaces. [Athalye, Carlini and Wagner, *Obfuscated Gradients*, ICML 2018](https://proceedings.mlr.press/v80/athalye18a.html), [authors' code](https://github.com/anishathalye/obfuscated-gradients), [Khomsky, Maloyan and Nutfullin, prompt-injection study, DCCN 2024 proceedings](https://arxiv.org/abs/2406.14048), [Jiang, Tan and Yue, *RapGuard*](https://arxiv.org/abs/2412.18826).
