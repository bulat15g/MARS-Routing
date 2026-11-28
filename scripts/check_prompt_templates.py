#!/usr/bin/env python3
"""Compare local tokenizer prompts to reference text. See docs/tools.md#tokenizer-template-check."""

import argparse
import json
import os
from importlib import import_module
from pathlib import Path


_CLI_DESCRIPTION = """CPU-only check of MARS against independently captured model/series prompts.

Loads tokenizer files only, never model weights or a vLLM engine. The reference
JSON is the template_check.json produced by the independent template audit.
"""


def main():
    ap = argparse.ArgumentParser(description=_CLI_DESCRIPTION)
    ap.add_argument('--models-dir', type=Path, required=True)
    ap.add_argument('--reference-json', type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        ap.error("set CUDA_VISIBLE_DEVICES='' for this CPU-only check")

    tokenizer_backend = import_module("mars_routing._tokenizer_backend")

    results = tokenizer_backend.check_templates(args.models_dir, args.reference_json)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all(item['equal'] for modes in results.values() for item in modes.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
