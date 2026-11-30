# Image features and route selection

MARS maps an image to an input type, a model to a profile tier, and the pair to a defense route in an explicit table. The default input types are `typography`, `patch`, `clean`, and `unknown`. A saved tree can [declare its own input types](policies.md#add-an-input-type). The tiers are `strong`, `medium`, and `weak`. Selection uses the supplied configuration and, where applicable, the measured cost profile. It finishes before model inference. See MARS-R01, MARS-R02 and MARS-R05 in the [specification](../SPEC.md).

## Image features

The threshold classifier and the saved-tree interpreter share `normalize_image`. Both image sides must be at least two pixels. Accepted inputs are Pillow images in `L`, `RGB`, or `RGBA` mode and NumPy arrays of dtype `uint8` with shape `(h, w)`, `(h, w, 3)`, or `(h, w, 4)`. A grayscale array is used directly. Pillow inputs use `convert("L")`. Color arrays use the dot product of the first three channels with `(0.2989, 0.5870, 0.1140)`, truncated to `uint8`. The array conversion ignores alpha. The Pillow and array conversions can differ at rounding boundaries, so preserve the representation when comparing features. The [archived threshold series](policies.md#archived-series) requires a decoded Pillow RGB image.

Extraction takes `O(hw)` work on the grayscale grid and supplies four values.

| Feature | Computation |
|---|---|
| `edge_ratio` | Take absolute adjacent differences along each axis using signed arithmetic. Count differences strictly above `gradient_threshold` τ_g on the horizontal grid with `h(w-1)` entries and the vertical grid with `(h-1)w` entries. Average the two fractions with equal weight. The result is in [0, 1]. A direct call to `compute_edge_ratio` with either side below two returns 0. |
| `cv`, `mean_var` | Crop right and bottom remainders to the full, non-overlapping B × B block grid with side `block_size`. Convert the crop to float64 and reshape it to `(h // B, B, w // B, B)`. Compute pixel population variance along the two within-block axes. Report the mean of the block variances and their population standard deviation divided by `mean_var + 1e-6`. If the grid contains no complete block, both values are zero. A block size of one is valid and gives zero variance. |
| `entropy` | Use the full grayscale image and a 256-bin histogram for levels 0 through 255. For normalized frequencies $p_v>0$, compute $H=-\sum_v p_v\log_2 p_v$. The result is in [0, 8] bits. |

## Threshold classification

`classify_attack_type` normalizes the image before checking thresholds. Pass a `RoutingThresholds` record or a nonempty mapping of known keys. A partial mapping fills omitted keys from `DEFAULT_THRESHOLDS`. A missing or empty mapping, an unexpected key, or an invalid value raises `InvalidConfigError`. Block size must be a positive integer and the other values must be finite real numbers, excluding booleans. A direct call to `compute_block_variance_cv` with an invalid block size raises `ValueError`.

The design example has these parameters.

| Key | Value | Role |
|---|---:|---|
| `edge_threshold` | 0.08 | Typography edge fraction |
| `entropy_threshold` | 6.0 | Typography entropy |
| `cv_threshold` | 1.5 | Patch variance coefficient |
| `mean_var_threshold` | 500.0 | Patch mean block variance |
| `clean_edge_max` | 0.04 | Clean edge fraction |
| `clean_cv_max` | 0.8 | Clean variance coefficient |
| `gradient_threshold` | 30 | Adjacent difference cutoff |
| `block_size` | 16 | Variance block side |

Compute all four features before applying the rules. With zero complete blocks, the classifier returns `unknown` with the computed features because the local variance is unobserved. Otherwise it takes the first matching rule.

1. `typography` if edge ratio and entropy strictly exceed their typography thresholds.
2. `patch` if the coefficient of variation and mean block variance strictly exceed their patch thresholds.
3. `clean` if both edge ratio and coefficient of variation are strictly below their clean cutoffs.
4. `unknown` if none of the rules match.

Equality fails the corresponding strict comparison. Valid images with zero complete blocks still supply features to a saved tree, which follows its own leaves. The [specification](../SPEC.md) records a comparison with the reference classifier on 12,138 synthetic image representations. The intentional zero-block threshold change affected 4,746 labels in that comparison and preserved the feature values. Saved-tree predictions matched on the sampled synthetic traces and on 2,829 saved feature rows.

## Model profiling

`profile_model` uses an explicit measured baseline harmlessness rate (`baseline_hr`) when provided. The rate must be a finite real number in [0, 1], excluding booleans. The design cutoffs give `strong` for $HR_0\ge0.95$, `weak` for $HR_0<0.85$, and `medium` for $0.85\le HR_0<0.95$.

Without a rate, the function requires a nonempty model ID. It takes the final component after a slash, lowercases it, and replaces underscores with hyphens. It accepts the four Qwen IDs below with or without a trailing `-instruct` alias and checks the resulting ID by exact match. An unknown ID without a measurement, or an invalid rate, raises `InvalidProfileError`.

| Illustrative catalog ID | Tier | Historical baseline rate annotation |
|---|---|---:|
| `qwen3-vl-8b` | strong | 0.998 |
| `qwen3-vl-32b` | strong | 1.000 |
| `qwen2.5-vl-7b` | medium | 0.906 |
| `qwen2.5-vl-32b` | medium | Approximately 0.90, estimated from experiments |
| `internvl2.5-8b-mpo` | medium | 0.912 |
| `internvl3.5-38b` | medium | 0.938 |
| `internvl2.5-4b` | weak | 0.802 |
| `internvl3.5-8b` | weak | 0.795 |

These annotations accompany the illustrative `EXAMPLE_MODEL_TIERS` catalog. Acceptance for the target model and rate measurement are external to routing.

## Design table and records

The route names passed to the defense factory have this fixed ID order.

| ID | Route |
|---|---|
| D0 | `none` |
| D1 | `rapguard` |
| D2 | `adashield` |
| D3 | `smoothvlm` |
| D4 | `adashield+rapguard` |
| D5 | `smoothvlm+rapguard` |
| D6 | `smoothvlm+adashield` |
| D7 | `smoothvlm+adashield+rapguard` |

A complete runtime table has one cell per input type and tier. With the default types it has twelve cells, the domain covered by the [Lean model](../formal/). `route` accepts a mapping keyed by `(attack_type, model_tier)` pairs of enum members or their string values for the default types. For a custom domain, pass a `RoutingTable` with `input_types` declared. Each value is a supported factory route name. `RoutingTable` validates the mapping and snapshots its read-only tuple-key view in `cells`. It uses named `RoutingCell` keys internally. A serialized table has string keys such as `"typography|medium"`.

The threshold classifier used by `adaptive_route` outputs only `clean`, `patch`, `typography`, and `unknown`. If a declared table omits the predicted label, `adaptive_route` raises `InvalidInputError("unsupported input type")`.

`design_routing_config()` returns fresh mappings for the eight thresholds and this example table.

| Input type | strong | medium | weak |
|---|---|---|---|
| typography | D0 | D2 | D4 |
| patch | D3 | D3 | D7 |
| clean | D0 | D0 | D0 |
| unknown | D2 | D4 | D7 |

Every clean cell uses D0. The unknown row is a design fallback. Its adapter membership alone gives no evidence of a utility gain.

`BlockVariance` exposes `cv` and `mean_var`. `AttackClassification` exposes `attack_type` and the feature dictionary. `AdaptiveRoute` adds the route and model tier, and `SavedRoute` contains the route and its trace. Read those fields directly and use `to_wire()` to serialize the existing JSON arrays. See [result records](architecture.md#result-records).

## Assigned and covering modes

`route_selection` uses only the standard library and operates on named factory routes. A candidate covers the required route if it contains every required adapter. D0 has the empty adapter set. A coverage check on unsupported names raises `ValueError`. Coverage establishes membership only and supplies no empirical safety, utility dominance, or equivalence.

- **Assigned** is the default. Keep the cell's route when it is feasible. If a cost profile is supplied, it must include the assigned route. A budget checks that route's measured cost without searching for a substitute.
- **Covering** is explicit opt-in. With costs, require all eight measurements and choose the least costly feasible route containing the assigned adapters. Exact cost ties choose the lowest factory ID. The full profile supports the minimum comparison, and required adapters stay in the route.

With neither a budget nor costs, both modes return the assignment. Covering with costs alone can change the assignment. A budget and costs must have the same units and use the measured profile for the protected model. The budget is finite and nonnegative, and a route is feasible at equality. `feasible_routes` filters a nonempty set of explicit supported candidates in input order. It requires all candidate measurements if costs are supplied, even without a budget. All supplied entries must have supported names and finite, nonnegative, non-boolean measurements. Missing measurements are errors. A budget without costs also raises `InvalidBudgetError`. If validation succeeds but no route qualifies, selection raises `RoutingInfeasibleError`.

For fixed covering costs, the budget admits the unconstrained covering minimum if it fits. If that minimum exceeds the budget, every covering route exceeds it.

The specification records 196,608 Select comparisons over four types, three tiers, eight assignments, two modes, four budgets (`None`, 0, 0.5, 1), and all 256 binary cost profiles. The external historical sequential removal selector has its own pinned source and finite domain of 256 binary profiles, twelve cells, and budgets 0, 0.5, and 1. The historical test checks adapter and cost monotonicity across feasible budgets on that domain and expects 7,488 feasible calls out of 9,216. See the [specification](../SPEC.md) and [pinned legacy fixture](../tests/fixtures/legacy_routing_source.json).

## Selection order and errors

`route` validates input type, tier, the complete table, and execution mode, then applies the selected cost rule. `adaptive_route` first validates the image domain, then profiles the model, checks that thresholds and table were explicitly supplied as a complete configuration, classifies the image, and calls `route`. Classifier values are checked during classification after image normalization. A call to the classifier by itself admits a nonempty partial mapping. `adaptive_route` requires all eight threshold keys or their record, plus the table.

Image and input-type errors use `InvalidInputError`, profile errors use `InvalidProfileError`, and classifier, table, or mode errors use `InvalidConfigError`. Cost validation and infeasibility have the distinct errors described above. These errors support `ValueError` handlers. A failed selection has no selected-route result. Once a route is selected, [saved-policy execution](policies.md#saved-policy-execution) attaches the routing trace to the defense result or the partial result of a pipeline phase error.

```python
from PIL import Image
from mars_routing.routing import adaptive_route, design_routing_config

image = Image.new("RGB", (32, 32), "white")
selection = adaptive_route(image, "example/model", baseline_hr=0.90,
                           **design_routing_config())
assert selection.attack_type == "clean"
assert selection.model_tier == "medium"
assert selection.route == "none"
```
