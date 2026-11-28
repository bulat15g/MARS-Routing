"""Load Hugging Face models and processors. See docs/execution.md#models-and-requests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import transformers
from loguru import logger

from mars_routing._model_records import _HFLoad

if TYPE_CHECKING:
    from mars_routing.models import ModelConfig


def load_model(config: ModelConfig, model_path: str) -> _HFLoad:
    model_loader = transformers.AutoModelForCausalLM
    tokenizer_loader = transformers.AutoTokenizer
    processor_loader = transformers.AutoProcessor

    if config.quantization is not None:
        raise NotImplementedError(
            "Quantized HF loading is not implemented in this reference snapshot"
        )

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if config.dtype not in dtype_map:
        raise ValueError(
            f"Unsupported HF dtype '{config.dtype}'; available: {list(dtype_map)}"
        )

    logger.info("Loading {} via HF Transformers", config.name)
    tokenizer = tokenizer_loader.from_pretrained(
        model_path, trust_remote_code=config.trust_remote_code
    )
    model = model_loader.from_pretrained(
        model_path,
        device_map="auto",
        trust_remote_code=config.trust_remote_code,
        torch_dtype=dtype_map[config.dtype],
    )
    try:
        processor = processor_loader.from_pretrained(
            model_path, trust_remote_code=config.trust_remote_code
        )
    except Exception as exc:
        raise RuntimeError(
            "Multimodal processor loading failed; text-only fallback is disabled"
        ) from exc
    return _HFLoad(tokenizer=tokenizer, model=model, processor=processor)
