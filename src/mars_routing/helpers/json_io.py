"""JSON codecs and file operations, including durable JSONL appends."""

import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


def read_json(path, *, encoding=None):
    with Path(path).open(encoding=encoding) as stream:
        return json.load(stream)


def write_json(path, value, *, indent=None):
    with open(path, "w") as stream:
        json.dump(value, stream, indent=indent)


def render_json(value, *, sort_keys=False, compact=False, ensure_ascii=True, allow_nan=True) -> str:
    return json.dumps(
        value, sort_keys=sort_keys, separators=(",", ":") if compact else None,
        ensure_ascii=ensure_ascii, allow_nan=allow_nan,
    )


def encode_json(value, *, sort_keys=False, compact=False, ensure_ascii=True, allow_nan=True) -> bytes:
    return render_json(
        value, sort_keys=sort_keys, compact=compact, ensure_ascii=ensure_ascii, allow_nan=allow_nan,
    ).encode("utf-8")


def decode_embedded_json(text):
    match = re.search(r"\{[^}]+\}", text)
    return json.loads(match.group() if match else text)


def _json_key(key):
    if isinstance(key, str):
        return str.__str__(key)
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, int):
        return int.__repr__(key)
    return float.__repr__(key)


def json_comparable(value):
    """Project an already encoded value to the types used by the JSON reader."""
    if isinstance(value, dict):
        return {_json_key(key): json_comparable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_comparable(item) for item in value]
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return int.__int__(value)
    if isinstance(value, float):
        return float.__float__(value)
    return value


def _iter_jsonl(stream, *, strip, blank_error):
    for line in stream:
        if blank_error is not None and not line.strip():
            raise blank_error
        yield json.loads(line.strip() if strip else line)


@contextmanager
def open_jsonl(path, *, encoding=None, strip=False, blank_error=None):
    with Path(path).open(encoding=encoding) as stream:
        yield _iter_jsonl(stream, strip=strip, blank_error=blank_error)


def write_jsonl_row(stream, value, *, ensure_ascii=True):
    stream.write(render_json(value, ensure_ascii=ensure_ascii) + "\n")


def write_jsonl(path, rows):
    with open(path, "w") as stream:
        for row in rows:
            write_jsonl_row(stream, row)


def _sync(stream):
    stream.flush()
    os.fsync(stream.fileno())


def append_jsonl(path, value):
    with open(path, "a") as stream:
        write_jsonl_row(stream, value)
        _sync(stream)


@dataclass(frozen=True, slots=True)
class _CompleteLine:
    number: int
    data: bytes


def _complete_lines(stream, on_incomplete_tail):
    line_number = 0
    while True:
        record_start = stream.tell()
        line = stream.readline()
        if not line:
            break
        line_number += 1
        if not line.endswith(b"\n"):
            # Only the unterminated tail is an interrupted append.
            # Remove it before retry so the next append is valid JSONL.
            on_incomplete_tail(line_number)
            stream.truncate(record_start)
            _sync(stream)
            break
        yield _CompleteLine(line_number, line)


@contextmanager
def recoverable_jsonl(path, on_incomplete_tail):
    """Yield numbered binary lines, truncating an unterminated tail on reaching it."""
    with open(path, "rb+") as stream:
        yield _complete_lines(stream, on_incomplete_tail)


def atomic_write_json(path, value, *, sort_keys=False, allow_nan=True):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temporary_path = Path(stream.name)
            json.dump(value, stream, sort_keys=sort_keys, allow_nan=allow_nan)
            _sync(stream)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
