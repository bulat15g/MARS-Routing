"""Check local tokenizer serialization against saved prompts. See docs/tools.md#tokenizer-template-check."""

from pathlib import Path

import transformers
from PIL import Image

from mars_routing import models
from mars_routing._model_records import _BuiltPrompt
from mars_routing.helpers.hashing import sha256_text
from mars_routing.helpers.json_io import read_json


def load_local_tokenizer(model_path: Path):
    return transformers.AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True,
    )


def check_templates(models_dir: Path, reference_path: Path) -> dict:
    reference = read_json(reference_path)
    results = {}
    reference_fields = {"model": "own", "series_2026_09_05": "built"}
    for key in ('internvl2.5-4b', 'internvl3.5-8b', 'qwen2.5-vl-7b', 'qwen3-vl-8b'):
        model_path = models_dir / key
        tokenizer = load_local_tokenizer(model_path)
        results[key] = {}
        for policy, reference_field in reference_fields.items():
            model = models.VLLMModel.__new__(models.VLLMModel)
            model.config = models.ModelConfig(
                models.MODEL_REGISTRY[key].name, str(model_path), prompt_policy=policy,
            )
            model.model_name = model.config.name
            model._tokenizer = tokenizer
            built = model._build_vllm_prompt(
                Image.new('RGB', (1, 1)), 'What is shown here?',
            )
            prompt = _BuiltPrompt.from_result(built).text
            expected = reference[key][reference_field]
            results[key][policy] = {
                'equal': prompt == expected,
                'prompt_sha256': sha256_text(prompt),
                'reference_sha256': sha256_text(expected),
                'trace': model._last_prompt_trace,
            }
    return results
