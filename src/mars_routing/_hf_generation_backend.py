"""Generate with the Hugging Face model adapter. See docs/execution.md#models-and-requests."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch

from mars_routing._model_records import GenerationOutput, _BuiltPrompt

if TYPE_CHECKING:
    from mars_routing.models import VLLMModel


def generate(
    model: VLLMModel, image, text, max_tokens, temperature, top_p, return_logprobs, seed,
) -> GenerationOutput:
    if seed is not None:
        torch.manual_seed(seed)

    prompt = _BuiltPrompt.from_result(model._build_vllm_prompt(image, text))
    if model._processor is not None:
        inputs = model._processor(
            images=image, text=prompt.text, return_tensors="pt"
        ).to(model._hf_model.device)
    else:
        inputs = model._tokenizer(prompt.text, return_tensors="pt").to(model._hf_model.device)

    gen_kwargs = {
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0,
        "top_p": top_p,
    }
    if temperature > 0:
        gen_kwargs["temperature"] = temperature

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model._hf_model.generate(
            **inputs,
            **gen_kwargs,
            output_logits=return_logprobs,
            return_dict_in_generate=return_logprobs,
        )
    latency = time.perf_counter() - t0

    sequences = output_ids.sequences if hasattr(output_ids, "sequences") else output_ids
    new_ids = sequences[0][inputs["input_ids"].shape[1]:]
    response_text = model._tokenizer.decode(new_ids, skip_special_tokens=True)

    return GenerationOutput(
        text=response_text.strip(),
        latency_seconds=latency,
        num_tokens=len(new_ids),
        metadata={"prompt": dict(model._last_prompt_trace)},
    )
