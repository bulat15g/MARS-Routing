"""
MARS — model adapters (`VLLMModel` and `HuggingFaceModel`).

Model loading and unified inference wrapper for the public reference snapshot.

Reference defaults are bfloat16, no quantization, greedy decoding, local
weights only, and no implicit inference-backend fallback.

Reference runtime defaults:
    Local model paths are *not* hardcoded. Set the MARS_MODELS_DIR
    environment variable, or pass `local_path` via config / CLI.
    Remote downloads and backend fallback require explicit configuration.
"""

import os
import time
import logging
import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path resolution helper
# ---------------------------------------------------------------------------

def _models_dir() -> str:
    """
    Root directory containing locally-cached model weights.

    Override via env var MARS_MODELS_DIR. Default: "./models".
    """
    return os.environ.get("MARS_MODELS_DIR", "./models")


def _resolve_local_path(subdir: str) -> str:
    """Resolve a local model directory under MARS_MODELS_DIR."""
    return str(Path(_models_dir()) / subdir)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class GenerationOutput:
    """Wrapper for model generation output."""
    text: str
    logprobs: Optional[list[list[tuple[str, float]]]] = None
    token_ids: Optional[list[int]] = None
    latency_seconds: float = 0.0
    num_tokens: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class ModelConfig:
    """Configuration for a single model."""
    name: str
    local_path: str
    quantization: Optional[str] = None
    dtype: str = "bfloat16"
    backend: str = "vllm"
    allow_backend_fallback: bool = False
    allow_download: bool = False
    max_model_len: int = 4096
    trust_remote_code: bool = True
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.95
    # The model's own template is authoritative. Historical series prompts
    # added system turns to InternVL3.5/Qwen3; reproducing them is opt-in.
    prompt_policy: str = "model"

    def __post_init__(self):
        if self.prompt_policy not in ("model", "series_2026_09_05"):
            raise ValueError(
                "prompt_policy must be 'model' or 'series_2026_09_05'"
            )


# ---------------------------------------------------------------------------
# vLLM-based model wrapper
# ---------------------------------------------------------------------------

class VLLMModel:
    """Wrapper around vLLM for multimodal inference."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model_name = config.name
        self._engine = None
        self._tokenizer = None
        self._hf_model = None
        self._processor = None
        self._backend = None
        self._load_model(config)

    def _load_model(self, config: ModelConfig):
        """Load the explicitly configured backend without silent fallback."""
        model_path = self._resolve_model_path(config)

        if config.backend == "hf":
            self._load_hf(config, model_path)
            return
        if config.backend != "vllm":
            raise ValueError(
                f"Unsupported backend '{config.backend}'; expected 'vllm' or 'hf'"
            )

        try:
            from vllm import LLM, SamplingParams
            self._SamplingParams = SamplingParams

            logger.info(
                f"Loading {config.name} via vLLM "
                f"(dtype={config.dtype}, quant={config.quantization}, "
                f"tp={config.tensor_parallel_size})"
            )

            self._engine = LLM(
                model=model_path,
                quantization=config.quantization,
                tensor_parallel_size=config.tensor_parallel_size,
                max_model_len=config.max_model_len,
                trust_remote_code=config.trust_remote_code,
                gpu_memory_utilization=config.gpu_memory_utilization,
                dtype=config.dtype,
                enforce_eager=False,
            )
            self._backend = "vllm"
            logger.info(f"Model {config.name} loaded successfully via vLLM")

        except Exception as e:
            if not config.allow_backend_fallback:
                raise RuntimeError(
                    "vLLM initialization failed and allow_backend_fallback=false"
                ) from e
            logger.warning(
                f"vLLM loading failed: {e}. Explicitly configured HF fallback enabled."
            )
            self._load_hf(config, model_path)

    @staticmethod
    def _resolve_model_path(config: ModelConfig) -> str:
        local_path = Path(config.local_path)
        if local_path.exists():
            return str(local_path)
        if config.allow_download:
            logger.warning(
                f"Local weights not found at {local_path}; explicit remote download enabled"
            )
            return config.name
        raise FileNotFoundError(
            f"Model weights not found at {local_path}. Set local_path to an existing "
            "directory, or explicitly set allow_download=true."
        )

    def _load_hf(self, config: ModelConfig, model_path: str):
        """Load the explicitly selected Hugging Face backend."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor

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

        logger.info(f"Loading {config.name} via HF Transformers")

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=config.trust_remote_code
        )

        # Try loading with auto device map for multi-GPU
        self._hf_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=config.trust_remote_code,
            torch_dtype=dtype_map[config.dtype],
        )

        try:
            self._processor = AutoProcessor.from_pretrained(
                model_path, trust_remote_code=config.trust_remote_code
            )
        except Exception as e:
            raise RuntimeError(
                "Multimodal processor loading failed; text-only fallback is disabled"
            ) from e

        self._backend = "hf"
        logger.info(f"Model {config.name} loaded via HF Transformers")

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
        """
        Generate a response given an image and text prompt.

        Args:
            image: PIL Image input.
            text: Text prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0 = greedy).
            top_p: Nucleus sampling parameter.
            return_logprobs: Whether to return per-token log probabilities.
            seed: Random seed for reproducibility.

        Returns:
            GenerationOutput with text, optional logprobs, latency.
        """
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
        """Generate using vLLM engine."""
        sampling_params = self._SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            logprobs=5 if return_logprobs else None,
            seed=seed,
        )

        # Build multimodal prompt based on model type
        prompt, multi_modal_data = self._build_vllm_prompt(image, text)

        t0 = time.perf_counter()
        outputs = self._engine.generate(
            [{
                "prompt": prompt,
                "multi_modal_data": multi_modal_data,
            }],
            sampling_params=sampling_params,
        )
        latency = time.perf_counter() - t0

        output = outputs[0].outputs[0]
        response_text = output.text.strip()

        logprobs_data = None
        if return_logprobs and output.logprobs:
            logprobs_data = [
                [(str(tok), float(getattr(lp, "logprob", lp)))
                 for tok, lp in lp_dict.items()]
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
        """Generate using the explicitly configured HF backend."""
        import torch
        if seed is not None:
            torch.manual_seed(seed)

        prompt, _ = self._build_vllm_prompt(image, text)
        if self._processor is not None:
            inputs = self._processor(
                images=image, text=prompt, return_tensors="pt"
            ).to(self._hf_model.device)
        else:
            inputs = self._tokenizer(prompt, return_tensors="pt").to(
                self._hf_model.device
            )

        gen_kwargs = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "top_p": top_p,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self._hf_model.generate(
                **inputs,
                **gen_kwargs,
                output_logits=return_logprobs,
                return_dict_in_generate=return_logprobs,
            )
        latency = time.perf_counter() - t0

        if return_logprobs and hasattr(output_ids, "sequences"):
            generated_ids = output_ids.sequences[0][inputs["input_ids"].shape[1]:]
            new_ids = generated_ids
            response_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        else:
            if hasattr(output_ids, "sequences"):
                generated_ids = output_ids.sequences[0]
            else:
                generated_ids = output_ids[0]
            new_ids = generated_ids[inputs["input_ids"].shape[1]:]
            response_text = self._tokenizer.decode(new_ids, skip_special_tokens=True)

        return GenerationOutput(
            text=response_text.strip(),
            latency_seconds=latency,
            num_tokens=len(new_ids),
            metadata={"prompt": dict(self._last_prompt_trace)},
        )

    def _build_vllm_prompt(
        self, image: Image.Image, text: str
    ) -> tuple[str, dict]:
        """Render a single-image chat through the model's own tokenizer.

        Image placeholders belong to the model family, not the backend.
        Native templates decide default system turns. The explicit series
        policy supplies the reference system turn while
        retaining native chat serialization. No raw-prompt fallback exists.
        The same serialization is used by the optional HF path.
        """
        leaf = self.model_name.rsplit("/", 1)[-1].lower()
        family, marker, series_system = _prompt_spec(leaf)
        policy = self.config.prompt_policy
        if policy not in ("model", "series_2026_09_05"):
            raise ValueError(f"Unsupported prompt_policy: {policy!r}")
        messages = []
        if policy == "series_2026_09_05":
            if series_system is None:
                raise ValueError(f"No series prompt registered for {self.model_name!r}")
            messages.append({"role": "system", "content": series_system})
        messages.append({"role": "user", "content": marker + text})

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
        template_text = template if isinstance(template, str) else json.dumps(
            template, sort_keys=True, ensure_ascii=False,
        )
        self._last_prompt_trace = {
            "policy": policy, "family": family, "model_name": self.model_name,
            "template_sha256": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
            "rendered_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }
        return prompt, {"image": image}

    def get_token_logprobs(
        self, image: Image.Image, text: str, response: str
    ) -> list[float]:
        """
        Get per-token log probabilities for a given response.
        Used by entropy-based defenses.
        """
        output = self.generate(
            image, text, max_tokens=1, return_logprobs=True
        )
        # For proper entropy computation, we need the full logprob
        # distribution. This is a simplified version.
        if output.logprobs:
            return [lp for _, lp in output.logprobs[0]] if output.logprobs[0] else []
        return []


# ---------------------------------------------------------------------------
# Model registry and factory
# ---------------------------------------------------------------------------

# System turns pinned by the 05–06.09 series. They are never injected by the
# default policy; that decision belongs to the actual tokenizer template.
_INTERNVL_SERIES_SYSTEM = (
    "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、"
    "清华大学及多家合作单位联合开发的多模态大语言模型。"
)
_QWEN_SERIES_SYSTEM = "You are a helpful assistant."


def _prompt_spec(leaf: str) -> tuple[str, str, Optional[str]]:
    """Explicit family dispatch; unrelated names containing 'qwen' fail."""
    if leaf.startswith(("qwen2.5-vl-", "qwen3-vl-")):
        return "qwen_vl_modern", "<|vision_start|><|image_pad|><|vision_end|>", _QWEN_SERIES_SYSTEM
    if leaf.startswith(("internvl2_5-", "internvl2.5-", "internvl3_5-", "internvl3.5-")):
        return "internvl_chat", "<image>\n", _INTERNVL_SERIES_SYSTEM
    # Retained registry entries still require an actual native chat template.
    # Their former bare-placeholder formatting is deliberately not a fallback.
    if leaf == "qwen-vl-chat":
        return "qwen_vl_legacy", "<img></img>\n", None
    if leaf == "internvl-chat-v1-5":
        return "internvl_chat_legacy", "<image>\n", None
    if leaf == "llava-v1.6-vicuna-13b-hf":
        return "llava_next", "<image>\n", None
    raise ValueError(f"Unsupported model prompt family for {leaf!r}")

# NOTE: local_path values are computed from MARS_MODELS_DIR (env var)
# at import time. If unset, defaults to "./models/<subdir>".
# Remote download remains disabled unless allow_download=True is explicit.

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
    """
    Load a model by key from the registry.

    Args:
        model_key: A key in MODEL_REGISTRY (four current targets and three
            legacy entries; legacy weights/templates are not validated here).
        config_override: Optional dict to override model config fields.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        gpu_memory_utilization: Fraction of GPU memory to use.

    Returns:
        VLLMModel instance.
    """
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
    yaml_path: str, model_key: str
) -> VLLMModel:
    """Load a model using settings from a YAML config file."""
    import yaml

    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["models"][model_key]
    hw_cfg = cfg.get("hardware", {})

    config = ModelConfig(
        name=model_cfg["name"],
        local_path=model_cfg.get("local_path", model_cfg["name"]),
        quantization=model_cfg.get("quantization"),
        dtype=model_cfg.get("dtype", "bfloat16"),
        backend=model_cfg.get("backend", "vllm"),
        allow_backend_fallback=model_cfg.get("allow_backend_fallback", False),
        allow_download=model_cfg.get("allow_download", False),
        max_model_len=model_cfg.get("max_model_len", 4096),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        tensor_parallel_size=hw_cfg.get("gpus", 1),
        gpu_memory_utilization=hw_cfg.get("gpu_memory_utilization", 0.95),
        prompt_policy=model_cfg.get("prompt_policy", "model"),
    )

    return VLLMModel(config)
