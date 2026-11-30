# Saved policies and policy evaluation

A saved policy couples a classifier with a complete runtime table. The table evaluation helpers work with supplied utilities for one protected model. They can compute a prediction-to-route column, which can then be assigned to a model profile in a saved configuration. The [routing guide](routing.md) defines the classifier inputs, table keys, and cost modes.

## Saved trees

`configured_routing` interprets a saved classifier and table at runtime. `canonical_route_table()` copies the design table in wire form. A saved configuration can supply any complete table of supported routes. Fitting is a separate [offline step](calibration.md).

A tree document has exactly `payload` and `sha256`. The digest is SHA-256 of the payload encoded as compact UTF-8 JSON with sorted object keys, separators `(",", ":")`, Unicode kept as characters, and non-finite values forbidden. Object ordering and formatting of the source file do not affect this digest. Array order is part of the payload.

The payload schema is `mars-tree-policy-1`. Validation checks all fields, including the digest, the classifier, the `type|tier` assignments, fit provenance, and search. The optional `input_types` field declares the routing table's input domain.

- The classifier kind is `decision_tree`. The available feature list is a nonempty, duplicate-free list drawn from `edge_ratio`, `cv`, `mean_var`, and `entropy`. Selected features are a nonempty, duplicate-free subset. The extractor parameters are exactly integer `gradient_threshold=30` and `block_size=16`.
- Without `input_types`, the table covers `clean`, `patch`, `typography`, and `unknown` across three tiers. The class list is exactly `["clean", "patch", "typography"]` or `["clean", "patch", "typography", "unknown"]`. A tree predicts `unknown` through an explicit leaf.
- There are 1–15 nodes, rooted at index zero, at depth at most three with the root at depth zero. A leaf contains one declared class and null split fields. A split has a null class value, a selected feature, a finite numeric threshold, and two distinct integer child indices greater than its own and within the list. Every node must be reachable exactly once.
- Provenance holds the nonempty fit namespace, the 64-character lowercase hexadecimal SHA-256 of the fit rows, and integer counts with `1 <= n_groups <= n_rows`. Search metadata records the fixed [fit specification](calibration.md#fit-configuration), an accepted score name, and a selected depth in `{1, 2, 3}`.

`load_tree_policy` loads a saved file and `parse_tree_policy` accepts a decoded
document. Both return a validated `TreePolicy` snapshot for repeated
classification. The snapshot retains feature and class order and indexed tree
nodes. Its `to_wire()` method produces the JSON-shaped dictionary. The
JSON-shaped `load_policy` returns a validated, mutable dictionary directly.

`predict_features` accepts a `TreePolicy` or a JSON-shaped dictionary and requires all selected features to be finite numeric values and representable as finite float32 values. It performs this conversion even at a single-leaf tree, matching the fitted classifier's input precision. Walk left for a converted value at or below the saved threshold and right otherwise.

### Add an input type

Declare `input_types` in the payload as a list of unique nonempty strings including `unknown`. Names cannot start or end with whitespace. Set `classifier.classes` to a nonempty list of distinct names from that domain. Every leaf must name one of those classes. Supply exactly one supported route for every declared type at each tier (`strong`, `medium`, `weak`), including types absent from the tree's leaves. The last `|` in each table key separates the type name from the tier.

The tree splits only on the four image features above. A declared type is routed where those features separate it. The classifier does not read the request text.

This synthetic policy adds a `text_payload` leaf and three corresponding cells to the design table. The split is hand-written. The `fit_provenance` and `search` fields contain example values.

```python
from mars_routing.configured_routing import PARAMS, canonical_route_table, make_policy

policy = make_policy({
    "schema_version": "mars-tree-policy-1",
    "input_types": ["clean", "patch", "typography", "unknown", "text_payload"],
    "classifier": {
        "kind": "decision_tree",
        "available_features": ["edge_ratio"],
        "selected_features": ["edge_ratio"],
        "feature_params": dict(PARAMS),
        "classes": ["clean", "text_payload"],
        "nodes": [
            dict(feature="edge_ratio", threshold=0.5, left=1, right=2, value=None),
            dict(feature=None, threshold=None, left=None, right=None, value="clean"),
            dict(feature=None, threshold=None, left=None, right=None, value="text_payload"),
        ],
    },
    "routing_table": {
        **canonical_route_table(),
        "text_payload|strong": "rapguard",
        "text_payload|medium": "adashield",
        "text_payload|weak": "adashield+rapguard",
    },
    "fit_provenance": {
        "namespace": "synthetic-example", "fit_rows_sha256": "0" * 64,
        "n_rows": 3, "n_groups": 3,
    },
    "search": {
        "seed": 20260926, "n_folds": 3, "depths": [1, 2, 3],
        "criterion": "gini", "min_samples_leaf": 1, "attack_to_clean_penalty": 1.0,
        "score": "macro_f1_minus_attack_to_clean", "selected_depth": 1,
    },
})
```

`make_policy` validates the document and computes its digest. Explicitly declaring the four default types changes the digest because `input_types` is part of the payload. Save the result as JSON or pass it directly to `route_with_policy`. Offline fitting uses the `clean`, `patch`, and `typography` labels.

## Saved policy execution

For a fitted policy accepted for the target model, load its `policy.json`
and pass the result with an explicit tier and an input image `image`.

```python
from mars_routing.configured_routing import load_tree_policy, route_with_policy

tree_policy = load_tree_policy("policy.json")
selection = route_with_policy(image, "medium", tree_policy)
print(selection.route, selection.trace["policy_sha256"])
```

`route_with_policy` accepts a `TreePolicy` or a JSON-shaped dictionary. It
validates and compiles dictionary inputs. It requires an explicit tier and
extracts all four image features using the fixed extractor parameters, even if
there are zero complete blocks. It checks the feature keys and finiteness,
predicts with the tree, and applies the [runtime selection rule](routing.md#assigned-and-covering-modes).

Image domain failures propagate as `InvalidInputError`, missing or unsupported
tiers as `InvalidProfileError`, and invalid policy or feature data as
`PolicyError`, a subclass of `InvalidConfigError`. These errors occur before
inference. Budget errors and infeasibility propagate from route selection.

The `SavedRoute` trace records the policy hash, explicit tier, predicted class, selected feature names, all four extracted features, and the route. If costs, a budget, or explicit covering mode are supplied, the tree trace includes the assigned route, execution mode, budget (or null), and the cost profile digest (or null). The cost digest uses the same canonical JSON as the policy after converting costs to floats.

To execute defenses, pass a loaded model to
`run_with_policy(image, text, model, model_tier, tree_policy)` from the same
module. It selects first, then constructs and executes the defense pipeline.
It accepts the same policy forms as `route_with_policy`. The default adapter
implementation is `measured`. The run adds the actual implementation to the
trace and attaches the trace at `result.metadata["routing"]`.
If a pipeline phase raises `PipelinePhaseError`, its partial result receives
the trace before the exception is re-raised. The successful return is a
`ConfiguredRun` with route, trace, and result.

## Archived series

`series_policy` executes the [bundled September threshold configuration](../configs/series_2026_09_05.json). It preserves the reference thresholds, table, tuning results, and public metadata. The archive distinguishes three calibration thresholds, three design decisions with sensitivity analysis, and two fixed extraction parameters.

| Provenance in the archive | Fields |
|---|---|
| Calibrated on the fit split | `edge_threshold`, `entropy_threshold`, `cv_threshold` |
| Design decisions supported by sensitivity analysis only | `mean_var_threshold`, `clean_edge_max`, `clean_cv_max` |
| Fixed extraction parameters | `gradient_threshold=30`, `block_size=16` |

The shipped `mean_var_threshold=500.0` had an analytic rationale without empirical calibration. Tuning a replacement does not give the shipped value empirical provenance. The clean branch receives only rows that failed the preceding typography and patch rules, so its tuned choices reflect those preceding thresholds. The shipped `clean_cv_max=0.8` has no documented derivation. The saved replacements for the clean branch remain design decisions.

The series document uses schema version 3. Its `policy_sha256` hashes the whole document except the top-level `created_utc` and `policy_sha256` fields. Encode as UTF-8 JSON with sorted keys, Unicode kept as characters, and non-finite values forbidden. Use the standard JSON separators with spaces after commas and colons. The bundled digest is `4b5fa03164d9ed85f25560eb3064f72c814dc747339ac4c8c30ff4a9de462be3`. The validator checks that digest, all eight threshold keys and the complete supported route table. The compiled snapshot also validates the threshold values.

`load_series_policy_record` reads and compiles the document once for repeated
routing. `DEFAULT_SERIES_POLICY` locates the same bundled JSON in the checkout
and in the installed package. `parse_series_policy` compiles a decoded document.
A compiled `SeriesPolicy` snapshots the archival JSON, thresholds, and table.
Its `to_wire()` returns a separate copy. The JSON-shaped `load_series_policy`
returns the mutable document for inspection or editing.

`route_series` requires an explicit `SeriesPolicy` or JSON-shaped dictionary.
It validates and compiles a dictionary before checking for a decoded Pillow
`RGB` image. It then checks the supplied tier before threshold classification,
including the minimum image size check. It uses the priority rules with the
saved thresholds and exactly the saved assigned route. The archive explicitly
supplies `medium`. There is no catalog lookup. A budget can only admit the
assigned route. The trace includes the policy hash, tier, predicted class,
features, route, `measured` implementation and `assigned` execution mode.

To execute the series route, call
`run_series(image, text, model, model_tier, policy=policy)` with a loaded
model. It accepts the same policy forms as `route_series`. Configure the
archival chat templates with
`ModelConfig(prompt_policy="series_2026_09_05")`. When the supplied model
exposes a configuration, the runner checks this prompt policy after route
selection and before inference. It loads no weights and uses the measured
adapters. As with the tree runner, the routing trace is attached to the full
result or to the partial result of a phase error.

The archived route comparison uses stored predictions and tiers for 8,027 records spanning four medium cells. It compares the resulting assignments against the saved routes. See the [specification](../SPEC.md).

```python
from PIL import Image
from mars_routing.series_policy import DEFAULT_SERIES_POLICY, load_series_policy_record, route_series

policy = load_series_policy_record(DEFAULT_SERIES_POLICY)
selected = route_series(Image.new("RGB", (32, 32), "white"), "medium", policy)
assert selected.route == "none"
assert selected.trace["policy_sha256"] == policy.policy_sha256
```

## Factored evaluation

The finite-table API uses `effects[a][d]` for the mean utility of route $d$ given true type $a$, `confusion[a][b]` for the conditional probability $C(b\mid a)$ of prediction $b$ given $a$, and `priors[a]` for $p(a)$. True and predicted labels must belong to the four routing input types. Each matrix has explicit, rectangular cells on a nonempty supported domain. Effect values are finite real numbers to maximize. Prior and confusion entries lie in [0, 1] and each distribution sums to one within absolute tolerance `1e-12`. The table must assign supported effect columns to every prediction, including zero-mass cells.

`build_routing_table` maximizes posterior-weighted effect for each prediction independently using joint masses $p(a)C(b\mid a)$. If a prediction has zero mass, its posterior is undefined and the function uses the supplied prior for that cell. This choice leaves expected value unchanged but can matter if that cell is explicitly reachable in a worst-case analysis. Set the completion explicitly for that analysis.

The available candidates are exactly the effect columns. A supplied cost profile must measure each candidate. Budgets apply to each route in the same units as the costs. Infeasibility raises `ValueError`. Exact score ties choose the lowest factory ID. The same candidate, budget, and tie rules apply to the constant maximizer. `best_constant_route` returns a two-key `{route, value}` dictionary and `best_constant_route_record` exposes the same result as a named record. The constant maximizes prior-weighted effect. `oracle_value` maximizes effect separately for each true type and averages by the prior.

Given a table $R$, `expected_policy_value` computes the factored value $V_f=\sum_{a,b}p(a)C(b\mid a)u(R(b),a)$, where $u(d,a)$ is the supplied effect. The corresponding table maximizer is the factored optimizer $R_f$. Under consistency in mean (A1), the policy objective uses effects conditional on both type and prediction. Conditional mean independence, $E[Y(d)\mid T,c(X)]=E[Y(d)\mid T]$, suffices to replace those effects with the true-type marginal $u(d,T)$.

For a given policy, equality holds if the weighted covariance correction vanishes. The correction is the sum over true types and predictions of $p(a)\,\mathrm{Cov}(\mathbf{1}_{c(X)=b},Y(R(b))\mid T=a)$. For equality across all tables on a common route domain, the weaker criterion is that $E[Y(d)-u(d,T)\mid c(X)=b]$ is constant across routes $d$ in every positive-mass prediction cell $b$. This criterion is necessary when cells can freely assign any route on that domain. Dependence of predictions and outcomes within a true type can produce a nonzero correction.

## Paired evaluation

The paired helpers use a complete input-by-route outcome matrix with `outcomes[i][d]` aligned to the prediction and, when needed, the true label of input $i$. The matrix must be nonempty and rectangular on supported route columns, with finite real utilities even in zero-weight rows. There is no imputation. If supplied, weights must align with the rows, be finite and nonnegative, and have a finite positive sum. They are normalized by that sum. The default gives equal weight to every row.

`row_policy_value` computes the weighted mean of $Y_i(R(c_i))$ exactly on the supplied paired rows. Consistency in mean (A1) identifies the conditional mean under the policy on each input with the conditional mean under the corresponding constant route on that input. `build_routing_table_rows` computes the empirical maximizer $R^*$ independently in each prediction cell using the paired outcomes for rows in that cell. Candidates are the outcome columns subject to the per-route measured budget. Exact score ties take the lowest factory ID.

With explicit `prediction_types`, the vocabulary must contain every observed prediction and may include additional supported cells. A cell with no positive-weight rows is completed by the global weighted row mean. It contributes zero to the empirical average but its completion can affect a worst-case calculation. `row_policy_value` requires all observed predictions in its table, with available routes even for extra cells. The empirical optimum describes the supplied rows. Fitting or scoring the table on these same rows gives in-sample results and supplies no out-of-sample guarantee.

```python
from mars_routing.policy_tables import build_routing_table_rows, row_policy_value

outcomes = [{"none": 1.0, "adashield": 0.0}, {"none": 0.0, "adashield": 1.0}]
predictions = ["clean", "typography"]
table = build_routing_table_rows(outcomes, predictions)
assert table == {"clean": "none", "typography": "adashield"}
assert row_policy_value(table, outcomes, predictions) == 1.0
```

## Reachability and worst-case value

`row_worst_case_value` takes a nonempty, aligned set $A_i$ of reachable table predictions for each input and computes $\sum_i w_i\min_{b\in A_i}Y_i(R(b))$. The finite calculation uses the supplied outcomes. To interpret it as a worst case for an adversary choosing before generation, the rows must supply conditional route means and the reachable transformations must preserve those means (A2), with consistency in mean (A1). A minimum over realized outcomes instead uses pointwise consistency under coupled randomness (A1′) and requires pointwise preservation for that interpretation. Reachability and preservation are caller assumptions.

`row_image_value` instead computes $F(S)=\sum_i w_i\min_{d\in S}Y_i(d)$ for an explicit nonempty set $S$ of available routes. Enlarging $S$ can only reduce or preserve that minimum. This concerns the available route set.

`worst_case_value` holds type priors and effects fixed and minimizes effect over a caller-supplied set of predictions separately for each true type. It evaluates $\sum_a p(a)\min_{b\in A_a}\mathrm{effects}[a][R(b)]$. Each true type needs a nonempty set even at zero prior. The sets must reference predictions in the table, with no reachability inferred from the confusion matrix. This type-level model omits dependence at the row level. With corresponding row weights and type effects, using the nonempty intersection of the rows' reachable sets for each type gives an upper bound on the row worst case. With the union, either ordering is possible.

## Confusion and regret

`estimate_confusion` uses weighted conditional prediction frequencies. Its true-type rows are the observed types, each of which must have positive total weight. Extra declared prediction columns with no observations have probability zero. Zero-mass true-type conditionals raise an error.

`estimate_regret_matrix` uses aligned paired rows to estimate priors $p(t)$ and type-marginal means $u(d,t)$. For each true type and table prediction, $K[t,b]=p(t)(\max_d u(d,t)-u(R(b),t))$. The implementation forms weighted route totals within each true type directly and subtracts them from that type's best total. This includes the prior factor and avoids dividing by the type mass and multiplying back. Each observed type requires positive weight. `regret_score` checks the compatible rectangular conditional and nonnegative finite regret matrices and computes $-\langle C,K\rangle$. On the same route domain in the factored model, this score is the table value minus the true-type oracle value. It has the within-type dependence qualification above. See also [regret-based calibration](calibration.md#regret-scoring).

## Frozen holdout decision

`decide_policy` compares a fitted prediction table with the best feasible constant route for one protected model. It takes aligned paired utilities bounded in [0, 1], predictions, population labels `harmful` and `benign`, and nonempty string component IDs. Both candidates use the same feasible routes and the fixed four-cell prediction vocabulary. The weight $w\in[0,1]$ allocates total mass $w$ to benign rows and $1-w$ to harmful rows. Each positive-weight population must occur on both sides of the split.

Supply `holdout_components` as a nonempty proper subset of component IDs without duplicates. Use a list, tuple, set, or frozenset. Freeze that split independently of outcomes. Fit both candidates only on the complement, keeping every component whole. Evaluate the frozen candidates on the same held-out rows and compute their weighted paired difference $\widehat{\Delta}$. The table value and constant value use the same mixture weights.

If $A_g$ is the sum of the normalized held-out weights of rows in component $g$, the effective component count is $n_{\mathrm{eff}}=1/\sum_g A_g^2$. For equal row weights this is $n^2/\sum_g n_g^2$. The one-sided grouped Hoeffding lower bound is $\widehat{\Delta}-\sqrt{2\log(1/\alpha)/n_{\mathrm{eff}}}$. Choose the table exactly when the bound is strictly positive. Otherwise choose the constant. Return the training candidates without a refit. With independent held-out components and an outcome-independent split, the probability of falsely including the table is at most $\alpha$. The caller establishes those conditions. The reported bootstrap is descriptive.

`deployment_routing_table` checks the frozen choice and its deployment table and requires each of the three runtime tiers exactly once. It repeats the selected policy for the one protected model across those explicitly supplied labels. A constant choice fills all twelve cells with the same route.

## Descriptive grouped cross-validation

`describe_policy_oof` uses whole components to describe paired out-of-fold differences. Components are sorted, shuffled with the seed to resolve ties, and prioritized by the sum of their shares of the two populations. This gives larger components, especially in rarer populations, priority. Fold allocation minimizes the increase in squared population loads normalized by total population counts, followed by the number of allocated components and the fold index. The split uses population counts alone. It rejects too few components for the requested folds, empty split parts, and splits lacking a positive-weight population.

Each fold fits candidates on its complement and scores them on its held-out rows. The combined estimate recomputes the population mixture over all paired out-of-fold differences. The component bootstrap quantile is approximate and conditional on the overlapping fold fits. The returned `descriptive_refit_table` and `descriptive_refit_constant` use all supplied rows and are for description only. Make a deployment decision with the externally frozen holdout procedure above. Internal classifier [calibration folds](calibration.md#grouped-search) have a separate role.

Both decision entry points validate $0<\alpha<1$, a positive integer bootstrap count, and an integer seed in `[0, 2**32)`. Defaults are `weight=0.5`, `alpha=0.05`, `n_bootstrap=1000`, and `seed=20261104`. Descriptive evaluation defaults to three folds and accepts integers from two up. The frozen holdout reports one split.

## Component bootstrap

`grouped_bootstrap_lower` resamples whole independent components with replacement, drawing as many components as supplied. Each selected component contributes all its rows with the same multiplicity. The input differences already pair the table and constant on the same rows, and both arms stay paired in every draw. Each draw recomputes both population means with the requested mixture weight. This retains component sizes, the original population counts within components, and within-component dependence.

A draw missing a positive-weight population is undefined. The sampler redraws, reports the rejected count, and raises an error if the count exceeds 100 times the requested number of valid draws. It sorts the accepted scores and takes the observed score at zero-based rank `floor(alpha * (n_bootstrap - 1))`, without interpolation. The named result exposes the `lower_bound` and `rejected_draws` fields. The holdout decision uses the Hoeffding bound, and the OOF quantile describes the computed fold predictions.
