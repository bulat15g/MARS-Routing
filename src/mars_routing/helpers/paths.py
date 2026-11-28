"""Resolve paths and prepare output directories. See docs/architecture.md#helper-map."""

import os
from pathlib import Path

from mars_routing.errors import InvalidConfigError


def bundled_config_path(module_file: str, name: str) -> Path:
    package_dir = Path(module_file).resolve().parent
    config = package_dir / "configs" / name
    if not config.is_file() and package_dir.parent.name == "src":
        return package_dir.parents[1] / "configs" / name
    return config


def ensure_directory(path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def models_dir() -> str:
    """Return the configured model root. See docs/configuration.md#model-settings."""
    return os.environ.get("MARS_MODELS_DIR", "./models")


def resolve_local_path(subdir: str) -> str:
    """Resolve a registry subdirectory under the model root. See docs/configuration.md#model-settings."""
    return str(Path(models_dir()) / subdir)


def validate_text_path(value, field: str) -> None:
    message = f"{field} must be a string or text path-like object"
    try:
        path = os.fspath(value)
    except TypeError as exc:
        raise InvalidConfigError(message) from exc
    if not isinstance(path, str):
        raise InvalidConfigError(message)
