"""Check numeric and configuration value shapes. See docs/architecture.md#helper-map."""

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any, TypeGuard

from mars_routing.errors import InvalidConfigError


ConfigMapping = Mapping[str, Any]


def finite_number(value: float, context: str) -> float:
    try:
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value)):
            raise ValueError(f"{context} must be a finite number")
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{context} must be a finite representable number") from exc


def is_int_or_float(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def finite_int_or_float(value: Any, context: str, error_type: type[ValueError]) -> float:
    if not is_int_or_float(value):
        raise error_type(f"{context} is not numeric")
    if not math.isfinite(value):
        raise error_type(f"{context} is not finite")
    return float(value)


def has_exact_keys(value: Any, keys: set[str]) -> bool:
    return isinstance(value, dict) and set(value) == keys


def has_unique_nonempty_strings(values: object) -> TypeGuard[Sequence[str]]:
    return (isinstance(values, Sequence) and not isinstance(values, (str, bytes))
            and bool(values) and all(isinstance(value, str) and value for value in values)
            and len(values) == len(set(values)))


def sequence_items(values, context: str) -> list:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{context} must be a sequence")
    return list(values)


def config_mapping(value: object, path: str) -> ConfigMapping:
    if not isinstance(value, Mapping):
        raise InvalidConfigError(f"{path} must be a mapping")
    return value


def string_keyed_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise InvalidConfigError(f"{name} must be a mapping with string keys")
    return value


def config_field(value: Any, types: type | tuple[type, ...], path: str) -> Any:
    if not isinstance(value, types):
        raise InvalidConfigError(f"invalid value for {path}")
    return value


def read_config_field(
    data: ConfigMapping, key: str, default: Any, types: type | tuple[type, ...], path: str
) -> Any:
    return config_field(data.get(key, default), types, f"{path}.{key}")
