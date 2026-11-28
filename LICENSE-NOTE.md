# License and third-party artifacts

The code in this directory is under the [MIT License](LICENSE). Copyright (c) 2026
Bulat Nutfullin. Dependency licenses are separate from this grant.

No model weights, real benchmark datasets, private experiment outputs or API
credentials are redistributed here. Obtain those artifacts separately under their
own licenses and access terms. This directory's MIT license grants no rights to
external models, datasets, papers, services, upstream attack repositories or archived experiment executors.

## Direct dependencies

The table covers all direct requirements in `pyproject.toml` and the retained
requirements files, including optional research-environment packages. It records
upstream declarations inspected on 2026-11-04, not a dependency lockfile. A package
link identifies the primary metadata source; full license files and bundled
third-party notices for the selected version remain authoritative.

| Dependency | Used by | Declared license |
|---|---|---|
| [NumPy](https://pypi.org/project/numpy/) | Runtime/CPU | BSD-3-Clause for NumPy; reviewed package metadata also lists bundled 0BSD, MIT, Zlib and CC0-1.0 components. Binary wheels carry additional library notices. |
| [Pillow](https://pypi.org/project/Pillow/) | Runtime/CPU | MIT-CMU (historical PIL/Pillow license); bundled codec notices are separate. |
| [PyYAML](https://pypi.org/project/PyYAML/) | YAML configuration, `yaml`, `test`, `inference` and CPU requirements | MIT |
| [scikit-learn](https://pypi.org/project/scikit-learn/) | `calibration`, `test`, research requirements | BSD-3-Clause |
| [pytest](https://pypi.org/project/pytest/) | `test`, CPU requirements | MIT |
| [torch](https://pypi.org/project/torch/) | Optional inference | Composite declaration; see below. |
| [torchvision](https://pypi.org/project/torchvision/) | Optional inference | BSD (upstream BSD-3-Clause terms); bundled components retain their notices. |
| [transformers](https://pypi.org/project/transformers/) | Optional inference | Apache-2.0 |
| [accelerate](https://pypi.org/project/accelerate/) | Optional inference | Apache-2.0 |
| [vllm](https://pypi.org/project/vllm/) | Optional inference | Apache-2.0 |
| [huggingface-hub](https://pypi.org/project/huggingface-hub/) | Optional inference | Apache-2.0 |
| [qwen-vl-utils](https://pypi.org/project/qwen-vl-utils/) | Optional inference | Apache-2.0 |
| [openai](https://pypi.org/project/openai/) | Optional external judge client | Apache-2.0 |
| [SciPy](https://pypi.org/project/scipy/) | Research requirements; transitive fitter dependency | BSD-3-Clause for SciPy, with binary-library notices. |
| [pycocoevalcap](https://github.com/salaniz/pycocoevalcap/blob/master/license.txt) | Optional research metrics | BSD-2-Clause for the Python project. PyPI 1.2 metadata does not declare a license; this entry uses the upstream license text. Bundled Java scorers have separate terms. |
| [matplotlib](https://pypi.org/project/matplotlib/) | Optional research plots | Matplotlib license, based on the PSF license; bundled components retain their notices. |
| [seaborn](https://github.com/mwaskom/seaborn/blob/master/LICENSE.md) | Optional research plots | BSD-3-Clause |
| [tqdm](https://pypi.org/project/tqdm/) | Research requirements | MPL-2.0 AND MIT |
| [pandas](https://pypi.org/project/pandas/) | Research requirements | BSD-3-Clause |
| [loguru](https://pypi.org/project/loguru/) | Core runtime, CPU and research requirements | MIT |
| [setuptools](https://pypi.org/project/setuptools/) | Build backend | MIT |
| [wheel](https://pypi.org/project/wheel/) | Build backend | MIT |
| [build](https://pypi.org/project/build/) | Documented build frontend | MIT |

The inspected torch 2.14.1 distribution declares:
`Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause
AND BSL-1.0 AND MIT`. The inspected torch 2.15.0 package metadata additionally
lists ISC and Zlib. These versions illustrate why a single historic license
label is insufficient for every permitted torch version. Neither optional
inference stack was installed or exercised by the CPU package checks.

The 1.0.0 reference CPU installation check used NumPy 2.2.6, Pillow 12.3.0, PyYAML 6.0.3,
pytest 9.2.0 and scikit-learn 1.9.0. Their installed metadata and license files
were inspected without importing inference libraries. The project does not
vendor these distributions. Transitive dependencies and binary components are
not new direct MARS dependencies; retain their own notices when building an
environment or redistributing binaries.

The Lean sources use Lean 4.19.0 and its standard library, under Apache-2.0;
the toolchain is obtained separately and is not bundled in the Python package.
