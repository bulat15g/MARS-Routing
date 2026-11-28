"""Load the optional PyYAML parser at the file boundary."""

from os import PathLike
from typing import Any

import yaml


def read_yaml(path: str | PathLike[str]) -> Any:
    with open(path) as stream:
        return yaml.safe_load(stream)
