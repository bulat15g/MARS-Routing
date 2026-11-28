"""Optional vLLM model loader."""

from __future__ import annotations

from importlib import import_module
from sys import modules
from typing import TYPE_CHECKING

import vllm
from loguru import logger

from mars_routing._model_records import _VLLMLoad

if TYPE_CHECKING:
    from mars_routing.models import ModelConfig


def load_engine(config: ModelConfig, model_path: str) -> _VLLMLoad:
    # Resolve the current SDK so a preloaded backend also honors injected SDKs.
    sdk = vllm if modules.get("vllm") is vllm else import_module("vllm")
    sampling_params = sdk.SamplingParams
    logger.info(
        "Loading {} via vLLM (dtype={}, quant={}, tp={})",
        config.name, config.dtype, config.quantization, config.tensor_parallel_size,
    )
    engine = sdk.LLM(
        model=model_path,
        quantization=config.quantization,
        tensor_parallel_size=config.tensor_parallel_size,
        max_model_len=config.max_model_len,
        trust_remote_code=config.trust_remote_code,
        gpu_memory_utilization=config.gpu_memory_utilization,
        dtype=config.dtype,
        enforce_eager=False,
    )
    return _VLLMLoad(engine=engine, sampling_params=sampling_params)
