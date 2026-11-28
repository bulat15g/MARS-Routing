"""Read the declared or locally recorded revision of model weights."""

from pathlib import Path

from loguru import logger

from mars_routing.helpers.json_io import read_json


def resolve_model_path(config) -> str:
    local_path = Path(config.local_path)
    if local_path.exists():
        return str(local_path)
    if config.allow_download:
        logger.warning(
            "Local weights not found at {}. Explicit remote download enabled.", local_path,
        )
        return config.name
    raise FileNotFoundError(
        f"Model weights not found at {local_path}. Set local_path to an existing "
        "directory, or explicitly set allow_download=true."
    )


def weight_revision(model_config):
    """Identify a supplied revision or local HF snapshot; absence remains explicit.

    This reads only metadata, never weight tensors. A revision identifies the
    declared snapshot; it is not a content digest of all weight files.
    """
    for key in ("weights_revision", "revision"):
        if model_config.get(key):
            return {"value": str(model_config[key]), "source": key}
    local = model_config.get("local_path")
    if local:
        path = Path(local).resolve()
        if path.parent.name == "snapshots":
            return {"value": path.name, "source": "hf_snapshot_directory"}
        config_path = path / "config.json"
        if config_path.is_file():
            try:
                revision = read_json(config_path).get("_commit_hash")
            except (OSError, ValueError, AttributeError):
                revision = None
            if revision:
                return {"value": str(revision), "source": "config._commit_hash"}
    return {"value": None, "source": "unavailable"}
