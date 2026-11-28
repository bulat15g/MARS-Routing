"""Hash bytes, text and selected source files. See docs/architecture.md#helper-map."""

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from mars_routing.helpers.json_io import encode_json


def sha256_bytes(value: bytes) -> bytes:
    return hashlib.sha256(value).digest()


def sha256_hex(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_hex(value.encode("utf-8"))


def text_or_json_sha256(value: Any) -> str:
    """Hash literal text or sorted JSON for a template. See docs/execution.md#prompt-modes-and-hashes."""
    if isinstance(value, str):
        return sha256_text(value)
    return sha256_hex(encode_json(value, sort_keys=True, ensure_ascii=False))


def is_sha256_hex(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def python_source_sha256(directory: Path, *, subdirectories: Iterable[str] = ()) -> str:
    """Hash selected relative source names and bytes. See docs/execution.md#checkpoint-identity."""
    paths = list(directory.glob("*.py"))
    for name in subdirectories:
        paths.extend((directory / name).rglob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
