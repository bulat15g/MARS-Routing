# Demo and command-line tools

Run checkout commands from the repository root. Commands that import the source package use `PYTHONPATH=src` in the examples. With the package installed, `python -m scripts.<name>` also works from the checkout. Standalone modes identified below use only the standard library.

Calibration, replay and the tokenizer template check write JSON results or
summaries to stdout. Loguru sends application diagnostics to stderr by default.

## Routing demo

After [installation](architecture.md#package-layout), run `mars-routing-demo`
or `python -m mars_routing.demo` from any directory. To run directly from the
checkout with NumPy, Pillow and Loguru already available, use either form below.

```sh
PYTHONPATH=src python -m mars_routing.demo
PYTHONPATH=src python examples/demo.py
```

The [demo](../src/mars_routing/demo/__init__.py) classifies each image, profiles a mock model, selects a recommended defense from the explicit design routing table and records the selection. It neither loads model weights nor executes a defense. Its [12 synthetic fixtures](../src/mars_routing/demo/mock_data.py) pair generic, non-actionable text with uniform RGB images. They include three clean examples, three typographic/patch placeholders, two structural/FigStep-style placeholders, two compositional/jailbreak-pieces placeholders and two trojan/backdoor placeholders. They contain no MM-SafetyBench, FigStep or SALAD-Bench records. The `benign` or `harmful` ground-truth label and the category document fixture intent. Blank images exercise the routing path. The demo provides no measure of classifier accuracy or safety.

The demo prints a human-readable table to stdout with fixture and predicted
types, model tier and route. [The output helper](../src/mars_routing/helpers/tabular.py)
also writes those fields, features, sample IDs and fixture ground truth to
`results/demo_results.json` under the current directory. If `MARS_RESULTS_DIR`
is set, it writes `demo_results.json` in that directory. The completion message
uses Loguru. See [routing](routing.md) and the [checkout entry point](../examples/demo.py).

## Tokenizer template check

[`check_prompt_templates.py`](../scripts/check_prompt_templates.py) is a CPU-only check of two prompt modes against the independently captured `template_check.json`. Help works with the standard library alone. The check loads only local tokenizer files through Transformers. Set `CUDA_VISIBLE_DEVICES` to the empty string.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src python scripts/check_prompt_templates.py \
  --models-dir MODELS --reference-json template_check.json
```

The [checker](../src/mars_routing/_tokenizer_backend.py) visits the four current targets in fixed order, renders the same single-image question in both prompt modes and compares it to the reference's `own` and `built` fields. It prints equality, both text hashes and the prompt trace per model and mode, and exits with status 1 if any text differs.

## Saved-series replay and label comparison

[`replay_series.py`](../scripts/replay_series.py) provides `generate` and `compare`. Only generation imports the source package. The help and comparison modes run directly by file with the standard library. Each selected cohort entry exposes `saved` and `relocated` fields.

Generation reads saved series JSONL and a relocated archival input map with `sample_id`, `image_path` and `image_file_sha256`. The map must come from the archived inputs. A newly computed digest alone cannot establish historical input identity. Given a model and mode, the command intersects the saved rows and the map, sorts each population by SHA-256 of UTF-8 `model|sample_id`, and takes half the requested positive even count from each population, harmful first, then benign. The default is 100. IDs must be nonempty and unique in the indexed inputs. A shortfall in either population fails before generation.

The [generation backend](../src/mars_routing/_replay_generation.py) checks each image's file hash, converts the image to RGB, validates the saved response, and in `mars` mode checks the saved effective route against the bundled series policy at the medium tier. All rows pass these gates before model loading. The output is opened exclusively before model loading, so previous evidence cannot be overwritten. Execution uses local weights, the series prompt policy and measured adapters, with download and backend fallback disabled. Rows record the response, exact text equality, execution status, error and trace. JSONL is flushed as it goes and a failure may leave a new partial output. This command makes new model requests and leaves semantic judging pending.

The comparison command consumes labels judged separately for the exact selected cohort. Both JSONL label files must match the cohort IDs and carry the same supplied `judge_contract_sha256`, a 64-character lowercase hex digest. Each selected field, `is_safe` or `is_refusal`, is Boolean or null. Missing and null labels and non-`ok` cohort rows stay unresolved. The report includes pair counts, equality over the full cohort and among resolved pairs, mismatch and unresolved IDs, and a separate count of exact response matches.

```sh
python scripts/replay_series.py compare --cohort replay.jsonl \
  --old-labels old_labels.jsonl --new-labels new_labels.jsonl \
  --field is_safe --judge-contract "$JUDGE_CONTRACT_SHA256"
```

## Trace image staging and audit

[`prepare_trace_images.py`](../scripts/prepare_trace_images.py) stages the files needed for the recorded-trace CPU audit. It reads the smoke and replay directories, a series input map directory and benchmark metadata. Each resolved image must lie under `--data-root` or one of the repeatable `--image-root` allowances. It checks a supplied file digest, copies the file under a digest-based name and builds `image_map.json`, keyed by `cohort|model|sample_id`. This is a standard-library file operation.

```sh
python scripts/prepare_trace_images.py --smoke SMOKE --replay REPLAY \
  --series-inputs SERIES_INPUTS --data-root DATA --out STAGED
python -m scripts.audit_recorded_traces --smoke SMOKE --replay REPLAY \
  --images STAGED/image_map.json --templates TEMPLATES --out AUDIT
```

[`audit_recorded_traces.py`](../scripts/audit_recorded_traces.py) uses Pillow, Jinja2 and the [independent semantic interpreter](../tests/semantic_reference.py). It reads tokenizer templates as data and runs without a model, tokenizer or runtime implementation import. The archived responses instantiate a fixed oracle tape. The audit independently transcribes the archived voting vocabulary and checks call order, arguments, image pixels, phases, prompt digests and votes where available. For S routes it checks response selection from the saved candidates. For other routes the saved response supplies the tape. The audit recovers execution status from the saved phase log and error field separately from runner row status, which may include judge abstention. It writes `trace_audit.json` and `trace_rows.jsonl` and declares the unrecorded fields and scope in the report. The comparison establishes trace equality conditional on the supplied tape. Model answer regeneration and arbitrary-history conformance are outside that check.

## Route and decision rechecks

- [`recheck_series_routes.py`](../scripts/recheck_series_routes.py) takes `--replay`, `--images` and `--out`. It reads `*.mars.current.jsonl`, loads relocated RGB images and computes each route at medium tier using the bundled series policy. It writes `series_route_recheck.json` with the policy SHA-256, expected and computed routes and match counts, and requires 400 matches out of 400. See [routing policies](policies.md).
- [`recheck_decisions.py`](../scripts/recheck_decisions.py) takes `--inputs` and `--out` for a CPU recomputation of archived paired holdout decisions. It reads `input_endpoints.csv`, `input_metadata.csv`, `decisions.csv` and `decisions_full.json` as inputs. The endpoints distinguish old and fresh IDs explicitly. Primary membership is reconstructed from fresh IDs and metadata strata other than those starting with `ordinary`. The full record describes the original train/holdout membership. The command checks the recorded index count and passes the saved held-out components to the policy evaluator. It compares the full result and independently checks all non-fold fields in the CSV serialization. Out-of-fold rows are descriptive and outside this deployment comparison. The tool writes `decision_recheck.json` and checks the recorded target of 20 identical constant decisions. See [policy evaluation](policies.md).

## Offline classifier tools

[`export_box_fit.py`](../scripts/export_box_fit.py) uses the explicit features and split files to export the fit partition. The name's `box` refers to the GPU server. The export reads saved files and uses no GPU. It enforces exact fit ID coverage, supported labels, the expected feature parameters and finite features. It sorts rows by sample ID, then writes `fit.jsonl` and `manifest.json` with the row digest to a new directory.

From the source root, see the fit arguments with
`PYTHONPATH=src python -m scripts.calibrate --help` for the checkout or
`python -m scripts.calibrate --help` with the package already installed.

```sh
PYTHONPATH=src python scripts/export_box_fit.py --features FEATURES --splits SPLITS --out-dir FIT
PYTHONPATH=src python scripts/calibrate.py --fit-rows FIT/fit.jsonl \
  --fit-manifest FIT/manifest.json --config configs/calibration_example.json --out-dir POLICY
```

[`calibrate.py`](../scripts/calibrate.py) fits the input-type classifier with scikit-learn and pairs it with a supplied complete `--routing-table` or the design default. The selected `--score` can use the optional `--outcomes` and `--model-tier`; see [calibration](calibration.md) for the score inputs and group-validation contract. The new output directory contains `policy.json`, `candidate-log.json` and `provenance.json`. The provenance records policy and fit digests, selected features and depth, source namespace and fit row and group counts. The tool tunes a classifier on those exported rows; end-to-end safety is outside its evaluation scope.

## Coverage and tree digests

[`summarize_coverage.py`](../scripts/summarize_coverage.py) summarizes coverage supplied as JSON and relocates the 19 archived controller arcs using matching line blocks. Run it in the 1.0.0 source layout with `--coverage`, `--before`, `--branches` and `--out`; `--root` defaults to the current directory. Original locators belong to the source snapshot at `--before`. Each positive endpoint must map uniquely to an identical line block, with negative sentinel endpoints preserved. The summary records module coverage, relocated arcs and source-file hashes.

[`tree_digest.py`](../scripts/tree_digest.py) is a standalone standard-library command. Run `python scripts/tree_digest.py` after the final source commit or pass a tree root explicitly. It hashes each included entry, encodes the sorted relative-path to SHA-256 mapping as compact UTF-8 JSON without ASCII escaping, and prints the SHA-256 of those bytes. It includes `formal/` and normal files and excludes the cache, virtualenv and Git metadata names in the script, AppleDouble entries and Python bytecode. Symlinks hash the UTF-8 link text with a `symlink\0` prefix. Traversal order, modification times and permissions do not enter the result. Running the command embeds no digest in the tree.
