"""Read YAML without loading the optional parser on module import."""

import importlib
from os import PathLike
from typing import Any


def read_yaml(path: str | PathLike[str]) -> Any:
    return importlib.import_module("mars_routing.helpers._yaml_backend").read_yaml(path)
