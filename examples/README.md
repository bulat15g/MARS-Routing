# MARS routing example

`mars_routing.demo` reads blank synthetic fixtures from its `mock_data.py`, extracts image
features and selects a route with the explicit `design_routing_config()` example.
The demonstration model profile uses an explicit baseline HR of `0.90`.

It loads no model, executes no defense, calls no judge and downloads no data.
Fixture categories describe examples, not expected classifier predictions.
The output is not evidence of classification accuracy or defense quality.

From the extracted package directory, install and run:

```sh
python -m pip install .
mars-routing-demo
# Equivalent:
python -m mars_routing.demo
```

The module and the example script also run directly from the repository root.

```sh
PYTHONPATH=src python -m mars_routing.demo
PYTHONPATH=src python examples/demo.py
```

Output is `results/demo_results.json` in the current directory, or
`MARS_RESULTS_DIR/demo_results.json` when that environment variable is set.
