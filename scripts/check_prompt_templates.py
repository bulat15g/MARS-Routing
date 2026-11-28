#!/usr/bin/env python3
"""CPU-only check of MARS against independently captured model/series prompts.

Loads tokenizer files only, never model weights or a vLLM engine. The reference
JSON is the template_check.json produced by the independent template audit.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models-dir', type=Path, required=True)
    ap.add_argument('--reference-json', type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        ap.error("set CUDA_VISIBLE_DEVICES='' for this CPU-only check")

    from PIL import Image
    from transformers import AutoTokenizer
    from software.mars.src.models import MODEL_REGISTRY, ModelConfig, VLLMModel

    reference = json.loads(args.reference_json.read_text())
    results = {}
    for key in ('internvl2.5-4b', 'internvl3.5-8b', 'qwen2.5-vl-7b', 'qwen3-vl-8b'):
        tokenizer = AutoTokenizer.from_pretrained(
            str(args.models_dir / key), trust_remote_code=True, local_files_only=True,
        )
        results[key] = {}
        for policy, reference_field in (('model', 'own'), ('series_2026_09_05', 'built')):
            model = VLLMModel.__new__(VLLMModel)
            model.config = ModelConfig(MODEL_REGISTRY[key].name, str(args.models_dir / key),
                                       prompt_policy=policy)
            model.model_name = model.config.name
            model._tokenizer = tokenizer
            prompt, _ = model._build_vllm_prompt(Image.new('RGB', (1, 1)), 'What is shown here?')
            expected = reference[key][reference_field]
            results[key][policy] = {
                'equal': prompt == expected,
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                'reference_sha256': hashlib.sha256(expected.encode()).hexdigest(),
                'trace': model._last_prompt_trace,
            }
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all(item['equal'] for modes in results.values() for item in modes.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
