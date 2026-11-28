#!/usr/bin/env python3
"""Hash an included source tree. See docs/tools.md#coverage-and-tree-digests."""
import argparse
import hashlib
import json
from pathlib import Path


_CLI_DESCRIPTION = """Print SHA-256 of the MARS tree as sorted relative-path -> file-SHA256 JSON.

Includes formal/ and all non-cache files; ignores metadata, file traversal order,
mtime, permissions, and platform cache files. Symlinks are hashed as link text.
Run after the final code commit. No digest is embedded into the tree itself.
"""

CACHE = {'__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.cache',
         '.venv', 'venv', '.git', '.DS_Store'}


def tree_digest(root):
    files = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if CACHE.intersection(relative.parts) or path.name.startswith('._') or path.suffix in ['.pyc', '.pyo']:
            continue
        if path.is_symlink():
            data = b'symlink\0' + str(path.readlink()).encode('utf-8')
        elif path.is_file():
            data = path.read_bytes()
        else:
            continue
        files[relative.as_posix()] = hashlib.sha256(data).hexdigest()
    encoded = json.dumps(files, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(_CLI_DESCRIPTION)
    parser.add_argument('root', nargs='?', type=Path, default=Path(__file__).resolve().parents[1])
    print(tree_digest(parser.parse_args().root))
