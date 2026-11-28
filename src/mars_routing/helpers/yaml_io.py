"""Delegate YAML reads to the optional parser. See docs/architecture.md#dependency-boundaries."""

import importlib
from os import PathLike
from typing import Any


def read_yaml(path: str | PathLike[str]) -> Any:
    return importlib.import_module("mars_routing.helpers._yaml_backend").read_yaml(path)
