# Working on MARS-Routing

Runtime code lives in `src/mars_routing/`. Start with the [architecture guide](docs/architecture.md) for module boundaries, public entry points and result records. Read the installed distribution version with `importlib.metadata.version("mars-routing")`.

## CPU checks

From the repository root, use an environment with the test extra installed.

```sh
python -m pip install '.[test]'
PYTHONPATH=src python -m mars_routing.demo
PYTHONPATH=src python -m pytest -q -rs tests
```

The demo exercises routing with synthetic images. Tests use substitute models and judges. The test extra supplies PyYAML for configuration tests and scikit-learn for CPU fitting checks. Archive-backed tests can skip when their external inputs are absent. See the [test guide](tests/README.md) for individual dependencies and [provenance](PROVENANCE.md#archival-reproduction) for archive setup. Keep full model inference, generation replay and GPU-dependent benchmark runs off CPU-only hosts.

## Repository contracts

- Keep `configs/`, `tests/fixtures/`, `tests/evidence/`, `formal/` and `tests/semantic_reference.py` byte-identical. Preserve test file names and the ordered requirement and property IDs in [SPEC.md](SPEC.md).
- Preserve the on-disk formats for policies, traces, results, checkpoints, manifests and fit exports. The bundled series policy digest is `4b5fa03164d9ed85f25560eb3064f72c814dc747339ac4c8c30ff4a9de462be3`.
- Return dataclasses with named fields for new result records. Serialize records explicitly with `to_wire()` where a wire format is defined. Prefer the record entry points named in the [result records guide](docs/architecture.md#result-records).
- Keep file I/O, hashing, formatting and shared validation in `helpers/` and domain logic in the owning modules. Route YAML reads through `mars_routing.helpers.yaml_io`.
- Use absolute imports at module scope and keep the import graph acyclic. Keep optional dependencies behind their backend boundaries.
- Use short docstrings that link to the relevant guide. Keep algorithm explanations and usage examples in `docs/`.
