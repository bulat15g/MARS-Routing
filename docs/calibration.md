# Offline classifier calibration

Calibration selects an input-type classifier from exported tuning rows and saves it with a route table. The caller can supply a complete table of supported routes, or the fitter can copy the design table. The search fits the classifier only, with no estimation of adapter effects or tuning of the routing table. The saved classifier is interpreted by the [tree runtime](policies.md#saved-trees). Archived threshold tuning is documented separately with the [series policy](policies.md#archived-series).

## Fit export and validation

Use `load_fit_export_record` to read a UTF-8 fit JSONL file and its JSON
manifest. It rejects blank lines and returns a `FitExport` snapshot with typed
rows and manifest. `parse_fit_export` applies the same validation to decoded
objects. The JSON-shaped `load_fit_export` returns a `FitExportWire` with the
decoded `rows` and `manifest`. Both result types provide `to_wire()`, which
produces the existing JSON array with the row list first and the manifest second.

The manifest has exactly these fields.

| Field | Accepted value |
|---|---|
| `schema_version` | `mars-fit-export-1` |
| `namespace`, `source_namespace` | Nonempty strings identifying the export and its source |
| `split` | `fit` |
| `n_rows` | Positive integer matching the row count |
| `fit_rows_sha256` | Lowercase 64-character hexadecimal SHA-256 |
| `feature_params` | Exactly integer `gradient_threshold=30` and `block_size=16` |

The export must contain a nonempty list of rows sorted by `sample_id`. IDs are nonempty, unique strings. `fit_rows_sha256` covers the ordered list of decoded row objects using the [compact canonical JSON encoding](policies.md#saved-trees), so sequence order matters and JSONL formatting does not. Each row has exactly `sample_id`, `split`, `label`, `features`, `feature_params`, `text_sha256`, `source_image_sha256`, and `feature_image_sha256`. The split must be `fit`, the label one of `typography`, `patch`, and `clean`, and the parameters the same fixed pair as in the manifest. All three identity hashes use lowercase SHA-256 hex. The features must contain exactly `edge_ratio`, `cv`, `mean_var`, and `entropy`, with finite integer or float values, excluding booleans. These checks validate the export as supplied. A matching digest establishes agreement with the declared row content.

The fitter accepts only the fit export under this contract. Internal fold holdouts come from that export. External test rows do not enter the fit or the paired outcome inputs.

## Fit configuration

The [example configuration](../configs/calibration_example.json) uses schema `mars-fit-config-1`. The available features may be any nonempty list of distinct runtime feature names. The other keys and values are fixed.

| Key | Required value |
|---|---|
| `depths` | Integer list `[1, 2, 3]` |
| `n_folds` | Integer `3` |
| `seed` | Integer `20260926` |
| `criterion` | `gini` |
| `min_samples_leaf` | Integer `1` |
| `attack_to_clean_penalty` | Float `1.0` |
| `class_labels` | `["typography", "patch", "clean"]` |
| `attack_labels` | `["typography", "patch"]` |
| `clean_label` | `clean` |

`load_fit_config` and `parse_fit_config` validate and snapshot this configuration. The fitting entry points validate the table, score and tier before invoking the optional scikit-learn backend. If regret scoring is requested, they also validate the paired outcomes before importing scikit-learn or starting the search. Loading and interpreting a saved tree requires no scikit-learn. Fitting with the backend unavailable raises `RuntimeError`.

## Identity components

Grouping takes the connected components of rows sharing a text hash or an image hash. A source image hash on one row can match a feature image hash on another. Image identities share a namespace for this cross-column comparison, and text identities remain separate. Links are transitive. The lexically smallest sample ID in a component names it, and the returned group labels align with the original row order. The groups capture these recorded identities within the fit export.

## Grouped search

The search uses three shuffled `StratifiedGroupKFold` splits with the configured seed. A component must stay on one side of each split. Every training fold must contain all three fit classes, and every held-out fold must contain at least one attack-labelled row. Folds violating those requirements are rejected.

Sort the available features and evaluate every nonempty subset at depths 1, 2, and 3. With all four features this gives 45 candidates. The feature matrix uses float32. Each candidate fits a Gini decision tree on the training rows of each fold and scores predictions on its held-out rows. The default score is `macro_f1_minus_attack_to_clean`. Macro F1 uses all three declared labels with zero for undefined F1 terms. The penalty is `1.0` times the fraction of held-out attack-labelled rows predicted `clean`.

A candidate's score is the unweighted mean of the three fold scores. Exact ties favor fewer features, then shallower depth, then lexical feature order. Refit the chosen feature set and depth on all supplied fit rows. The classifier exports indexed splits and thresholds, with each leaf using the class of the first maximum fitted class value. Fit-fold scores compare candidates within the supplied tuning rows. The [frozen holdout procedure](policies.md#frozen-holdout-decision) addresses a separate decision about using a fitted route table.

## Regret scoring

The optional `negative_expected_regret` score needs paired utilities keyed by exactly the fit sample IDs. All rows need the same nonempty set of supported route columns. Utilities must be finite, including those for candidates not selected by the table. The columns must cover the routes assigned to the three fit predictions in the supplied model tier. An invalid table, missing assigned route column, non-finite utility, extra or missing ID, or outcomes supplied with the default score raises `PolicyError`. The tier defaults to `medium` and identifies the table column used for scoring.

In each held-out fit fold estimate the conditional confusion matrix $\widehat C$ from its true labels and predictions, and the weighted regret matrix $\widehat K$ from its paired outcomes and the fixed route table column. Here the fold rows have equal weights. The criterion is $-\langle\widehat C,\widehat K\rangle$ in the [true-type marginal model](policies.md#confusion-and-regret). The regret benchmark maximizes over the supplied outcome columns for each type, and $\widehat K$ includes the fold's empirical prior. The score evaluates that factored model. Dependence between predictions and potential outcomes within a true type can make it differ from the exact paired-row criterion. The log still includes macro F1 and the attack-to-clean fraction for each fold.

## Output and provenance

`fit_policy_records` takes validated snapshots and returns a `FitResult` with
the policy, selected candidate, all candidates, fold groups, scikit-learn
version, and the fitted tree. Call `result.candidate_log()` to serialize the
candidate log. The JSON-shaped `fit_policy` takes decoded inputs and returns
a `LegacyFitResult` with `tree` and the dictionary fields `policy` and
`candidate_log`.

The saved policy keeps schema `mars-tree-policy-1` for either score. It records the fit namespace, fit row digest, row and component counts, search settings, selected features and depth, classifier, table, and policy digest. The candidate log adds the fold group sets, fold and candidate scores, fold row and attack counts, fold group counts, selected candidate, tie rule, and scikit-learn version. Regret scoring additionally records the score model `true_type_marginals`, the model tier, and a canonical digest of the supplied outcomes object in that log.

For a repository checkout with the optional backend available and an exported fit pair, run the calibration script with a new output directory.

```sh
PYTHONPATH=src python scripts/calibrate.py \
  --fit-rows fit.jsonl --fit-manifest manifest.json \
  --config configs/calibration_example.json --out-dir fitted
```

This writes `policy.json`, `candidate-log.json`, and `provenance.json`. The provenance record includes the source namespace and states the scope of the fit. The route table is supplied or copied from the design example, and end-to-end safety is outside this fitting procedure.
