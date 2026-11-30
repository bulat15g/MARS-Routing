# Changelog

## 2.1.0

- Saved tree policies can declare `payload.input_types` to configure the classifier's output labels and the routing table domain. Without the field, the input types are `clean`, `patch`, `typography`, and `unknown`. See [how to add an input type](docs/policies.md#add-an-input-type).
- The public Python API accepts `input_types` in `RoutingTable(...)`, `RoutingTable.from_wire(...)`, and `RoutingTable.validate_cells(...)`. With a declared table, `routing.route` accepts string labels. `RoutingCell.attack_type` accepts `AttackType | str`.

## 2.0.0

### Python API

Version 2.0.0 breaks the 1.0.0 Python API. Update imports and result handling when migrating.

- Import from `mars_routing.<module>`. The distribution is `mars-routing` and the runtime lives in `src/mars_routing/`. Update imports from `software.mars.src.*` and direct imports from the former `src/<module>.py` layout.
- Read result dataclasses by field and use `to_wire()` for records with a JSON representation. For saved data, use `load_tree_policy` or `parse_tree_policy`, `load_series_policy_record` or `parse_series_policy`, and `load_fit_export_record` or `parse_fit_export`. Use `fit_policy_records` and `best_constant_route_record` for named fit and route-choice results. The corresponding JSON-shaped entry points remain available.
- Shared I/O, hashing and validation live in `mars_routing.helpers`. Read YAML through `mars_routing.helpers.yaml_io`. Execution settings and the defense catalogue have typed readers. Optional inference, calibration and scoring dependencies load at their backend boundaries.

### Documentation and formats

- The README starts with the CPU demo. Topic guides cover package boundaries, configuration, saved policies, execution and metrics. The test guide groups contracts by topic and identifies archive and optional CPU dependencies.
- Saved policy, trace, result, checkpoint, manifest and fit-export formats remain compatible with 1.0.0.

### Removed

- The former Python import paths and positional access to results by unpacking or indexing.
- The unused `attacks.BenchmarkInfo` and `metrics.BenchmarkMetrics` metadata classes and the private `metrics._simple_bleu` helper.
- The incidental aliases `routing.ROUTE_TO_DEFENSE_ID`, `routing.InvalidBudgetError`, `route_selection.InvalidInputError`, `route_selection.InvalidProfileError` and `calibration.PARAMS`. Import the mapping from `route_selection`, the exception classes from `errors` and `PARAMS` from `configured_routing`.

## 1.0.0

Published the explicit-configuration research reference with routing, defense execution, CPU contracts and the historical verification evidence described in `PROVENANCE.md`.
