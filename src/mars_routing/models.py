"""Load multimodal models and run inference. See docs/execution.md#models-and-requests."""

import importlib
import os
import time
from dataclasses import dataclass, replace
from typing import Optional

from loguru import logger
from PIL import Image

from mars_routing._model_records import (
    GenerationOutput as GenerationOutput,
    TokenLogprob as TokenLogprob,
    _BuiltPrompt,
    _HFLoad,
    _VLLMLoad,
    _logprob_value,
)
from mars_routing.errors import InvalidConfigError
from mars_routing.execution_config import (
    PROMPT_POLICIES as PROMPT_POLICIES,
    _is_prompt_policy,
    build_model_config,
    validate_inference_resources,
    validate_model_options,
)
from mars_routing.helpers.hashing import sha256_text, text_or_json_sha256
from mars_routing.helpers.model_files import resolve_model_path
from mars_routing.helpers.paths import (
    models_dir as _models_dir,
    resolve_local_path as _resolve_local_path,
    validate_text_path,
)
from mars_routing.helpers.yaml_io import read_yaml as _read_yaml


@dataclass
class ModelConfig:
    """Validate settings for one model. See docs/configuration.md#model-settings."""
    name: str
    local_path: str | os.PathLike[str]
    quantization: Optional[str] = None
    dtype: str = "bfloat16"
    backend: str = "vllm"
    allow_backend_fallback: bool = False
    allow_download: bool = False
    max_model_len: Optional[int] = 4096
    trust_remote_code: bool = True
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.95
    prompt_policy: str = "model"

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidConfigError("name must be a nonempty string")
        validate_text_path(self.local_path, "local_path")
        if self.quantization is not None and not isinstance(self.quantization, str):
            raise InvalidConfigError("quantization must be a string or None")
        if not isinstance(self.dtype, str) or not self.dtype.strip():
            raise InvalidConfigError("dtype must be a nonempty string")
        for name in ("allow_backend_fallback", "allow_download", "trust_remote_code"):
            if not isinstance(getattr(self, name), bool):
                raise InvalidConfigError(f"{name} must be a boolean")
        validate_model_options(self.backend, self.prompt_policy, self.max_model_len)
        validate_inference_resources(
            self.tensor_parallel_size, self.gpu_memory_utilization, parallel_field="tensor_parallel_size"
        )


class VLLMModel:
    """Run multimodal inference through vLLM or Hugging Face. See docs/execution.md#models-and-requests."""

    def __init__(self, config: ModelConfig):
        if isinstance(config, ModelConfig):
            config._validate()
        self.config = config
        self.model_name = config.name
        self._engine = None
        self._tokenizer = None
        self._hf_model = None
        self._processor = None
        self._backend = None
        self._load_model(config)

    def _load_model(self, config: ModelConfig):
        """Initialize the selected backend and apply configured fallback. See docs/execution.md#models-and-requests."""
        model_path = self._resolve_model_path(config)

        if config.backend == "hf":
            self._load_hf(config, model_path)
            return
        if config.backend != "vllm":
            raise InvalidConfigError(
                f"Unsupported backend '{config.backend}'; expected 'vllm' or 'hf'"
            )

        try:
            backend = importlib.import_module("mars_routing._vllm_backend")
            loaded = backend.load_engine(config, model_path)
            if isinstance(loaded, _VLLMLoad):
                self._engine = loaded.engine
                self._SamplingParams = loaded.sampling_params
            else:
                self._engine, self._SamplingParams = loaded
            self._backend = "vllm"
            logger.info("Model {} loaded successfully via vLLM", config.name)

        except Exception as e:
            if not config.allow_backend_fallback:
                raise RuntimeError(
                    "vLLM initialization failed and allow_backend_fallback=false"
                ) from e
            logger.warning(
                "vLLM loading failed: {}. Explicitly configured HF fallback enabled.", e,
            )
            self._load_hf(config, model_path)

    @staticmethod
    def _resolve_model_path(config: ModelConfig) -> str:
        return resolve_model_path(config)

    def _load_hf(self, config: ModelConfig, model_path: str):
        """Initialize the Hugging Face backend. See docs/execution.md#models-and-requests."""
        backend = importlib.import_module("mars_routing._hf_backend")
        loaded = backend.load_model(config, model_path)
        if isinstance(loaded, _HFLoad):
            self._tokenizer = loaded.tokenizer
            self._hf_model = loaded.model
            self._processor = loaded.processor
        else:
            self._tokenizer, self._hf_model, self._processor = loaded
        self._backend = "hf"
        logger.info("Model {} loaded via HF Transformers", config.name)

    def generate(
        self,
        image: Image.Image,
        text: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        return_logprobs: bool = False,
        seed: Optional[int] = None,
    ) -> GenerationOutput:
        """Generate from a PIL image and text and return a generation record. See docs/execution.md#models-and-requests."""
        if self._backend == "vllm":
            return self._generate_vllm(
                image, text, max_tokens, temperature, top_p,
                return_logprobs, seed
            )
        if self._backend == "hf":
            return self._generate_hf(
                image, text, max_tokens, temperature, top_p,
                return_logprobs, seed
            )
        raise RuntimeError("Inference backend is not initialized")

    def _generate_vllm(
        self, image, text, max_tokens, temperature, top_p,
        return_logprobs, seed
    ) -> GenerationOutput:
        """Run generation through the vLLM engine. See docs/execution.md#models-and-requests."""
        sampling_params = self._SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            logprobs=5 if return_logprobs else None,
            seed=seed,
        )

        prompt = _BuiltPrompt.from_result(self._build_vllm_prompt(image, text))

        t0 = time.perf_counter()
        outputs = self._engine.generate(
            [{
                "prompt": prompt.text,
                "multi_modal_data": prompt.multi_modal_data,
            }],
            sampling_params=sampling_params,
        )
        latency = time.perf_counter() - t0

        output = outputs[0].outputs[0]
        response_text = output.text.strip()

        logprobs_data = None
        if return_logprobs and output.logprobs:
            logprobs_data = [
                [
                    TokenLogprob(str(tok), float(getattr(lp, "logprob", lp))).to_wire()
                    for tok, lp in lp_dict.items()
                ]
                for lp_dict in output.logprobs
            ]

        return GenerationOutput(
            text=response_text,
            logprobs=logprobs_data,
            token_ids=list(output.token_ids) if output.token_ids else None,
            latency_seconds=latency,
            num_tokens=len(output.token_ids) if output.token_ids else len(response_text.split()),
            metadata={"prompt": dict(self._last_prompt_trace)}
                if hasattr(self, "_last_prompt_trace") else {},
        )

    def _generate_hf(
        self, image, text, max_tokens, temperature, top_p,
        return_logprobs, seed
    ) -> GenerationOutput:
        """Run generation through the Hugging Face backend. See docs/execution.md#models-and-requests."""
        backend = importlib.import_module("mars_routing._hf_generation_backend")
        return backend.generate(
            self, image, text, max_tokens, temperature, top_p, return_logprobs, seed,
        )

    def _build_vllm_prompt(
        self, image: Image.Image, text: str
    ) -> _BuiltPrompt:
        """Render single-image chat with the native tokenizer template. See docs/execution.md#prompt-modes-and-hashes."""
        leaf = self.model_name.rsplit("/", 1)[-1].lower()
        spec = _prompt_spec(leaf)
        policy = self.config.prompt_policy
        if not _is_prompt_policy(policy):
            raise ValueError(f"Unsupported prompt_policy: {policy!r}")
        messages = []
        if policy == "series_2026_09_05":
            if spec.series_system is None:
                raise ValueError(f"No series prompt registered for {self.model_name!r}")
            messages.append({"role": "system", "content": spec.series_system})
        messages.append({"role": "user", "content": spec.image_marker + text})

        if self._tokenizer is None:
            self._tokenizer = self._engine.get_tokenizer()
        template = getattr(self._tokenizer, "chat_template", None)
        if not template:
            raise ValueError(
                f"Model {self.model_name!r} has no chat_template; "
                "supply a verified model tokenizer template (raw fallback is disabled)"
            )
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        self._last_prompt_trace = {
            "policy": policy, "family": spec.family, "model_name": self.model_name,
            "template_sha256": text_or_json_sha256(template),
            "rendered_sha256": sha256_text(prompt),
        }
        return _BuiltPrompt(text=prompt, multi_modal_data={"image": image})

    def get_token_logprobs(
        self, image: Image.Image, text: str, response: str
    ) -> list[float]:
        """Read the first logprob row from a one-token generation. See docs/execution.md#models-and-requests."""
        output = self.generate(
            image, text, max_tokens=1, return_logprobs=True
        )
        if output.logprobs:
            first = output.logprobs[0]
            return [_logprob_value(entry) for entry in first] if first else []
        return []


_INTERNVL_SERIES_SYSTEM = (
    "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、"
    "清华大学及多家合作单位联合开发的多模态大语言模型。"
)
_QWEN_SERIES_SYSTEM = "You are a helpful assistant."


@dataclass(frozen=True)
class _PromptSpec:
    family: str
    image_marker: str
    series_system: Optional[str] = None


def _prompt_spec(leaf: str) -> _PromptSpec:
    """Select a prompt family from the model name. See docs/execution.md#prompt-modes-and-hashes."""
    if leaf.startswith(("qwen2.5-vl-", "qwen3-vl-")):
        return _PromptSpec(
            "qwen_vl_modern", "<|vision_start|><|image_pad|><|vision_end|>",
            _QWEN_SERIES_SYSTEM,
        )
    if leaf.startswith(("internvl2_5-", "internvl2.5-", "internvl3_5-", "internvl3.5-")):
        return _PromptSpec("internvl_chat", "<image>\n", _INTERNVL_SERIES_SYSTEM)
    if leaf == "qwen-vl-chat":
        return _PromptSpec("qwen_vl_legacy", "<img></img>\n")
    if leaf == "internvl-chat-v1-5":
        return _PromptSpec("internvl_chat_legacy", "<image>\n")
    if leaf == "llava-v1.6-vicuna-13b-hf":
        return _PromptSpec("llava_next", "<image>\n")
    raise ValueError(f"Unsupported model prompt family for {leaf!r}")


MODEL_REGISTRY = {
    "internvl2.5-4b": ModelConfig(
        name="OpenGVLab/InternVL2_5-4B",
        local_path=_resolve_local_path("internvl2.5-4b"),
        max_model_len=4096,
    ),
    "internvl3.5-8b": ModelConfig(
        name="OpenGVLab/InternVL3_5-8B",
        local_path=_resolve_local_path("internvl3.5-8b"),
        max_model_len=4096,
    ),
    "qwen2.5-vl-7b": ModelConfig(
        name="Qwen/Qwen2.5-VL-7B-Instruct",
        local_path=_resolve_local_path("qwen2.5-vl-7b"),
        max_model_len=16384,
    ),
    "qwen3-vl-8b": ModelConfig(
        name="Qwen/Qwen3-VL-8B-Instruct",
        local_path=_resolve_local_path("qwen3-vl-8b"),
        max_model_len=16384,
    ),
    "qwen_vl": ModelConfig(
        name="Qwen/Qwen-VL-Chat",
        local_path=_resolve_local_path("qwen-vl-14b"),
        trust_remote_code=True,
    ),
    "internvl": ModelConfig(
        name="OpenGVLab/InternVL-Chat-V1-5",
        local_path=_resolve_local_path("internvl-13b"),
        trust_remote_code=True,
    ),
    "llava_next": ModelConfig(
        name="lmms-lab/llava-v1.6-vicuna-13b-hf",
        local_path=_resolve_local_path("llava-next-13b"),
        trust_remote_code=True,
    ),
}


def load_model(
    model_key: str,
    config_override: Optional[dict] = None,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.95,
) -> VLLMModel:
    """Load a registry model with optional field overrides. See docs/execution.md#models-and-requests."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_key}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )

    config = replace(
        MODEL_REGISTRY[model_key],
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
    )

    if config_override:
        for k in config_override:
            if k not in ModelConfig.__dataclass_fields__:
                raise ValueError(f"Unknown model config override: {k}")
        config = replace(config, **config_override)

    return VLLMModel(config)


def load_model_from_yaml(
    yaml_path: str | os.PathLike[str], model_key: str
) -> VLLMModel:
    """Load a model using its YAML settings. See docs/configuration.md#model-settings."""
    config = build_model_config(_read_yaml(yaml_path), model_key, ModelConfig)
    return VLLMModel(config)
