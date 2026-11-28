"""Validated settings for the runner and YAML model loader. See docs/configuration.md#experiment-and-benchmark-settings."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import InitVar, dataclass, field
from numbers import Integral, Real
from os import PathLike
from types import MappingProxyType
from typing import Any, TypeVar

from mars_routing.errors import InvalidConfigError
from mars_routing.helpers.validation import (
    ConfigMapping as ConfigMapping,
    config_field as _field,
    config_mapping as _mapping,
    finite_number,
    read_config_field as _read,
)


PathValue = str | PathLike[str]
ModelConfigT = TypeVar("ModelConfigT")
PROMPT_POLICIES = ("model", "series_2026_09_05")
_PROMPT_POLICY_VALUES = frozenset(PROMPT_POLICIES)
_MODEL_BACKENDS = frozenset({"vllm", "hf"})
_DEFENSE_IMPLEMENTATIONS = frozenset({"measured", "faithful"})


def _is_prompt_policy(value: object) -> bool:
    # Use equality for str subclasses, which can override equality or be unhashable.
    if type(value) is str:
        return value in _PROMPT_POLICY_VALUES
    return isinstance(value, str) and value in PROMPT_POLICIES


def validate_model_options(backend: str, prompt_policy: str, max_model_len: int | None) -> None:
    # Keep the equality checks for str subclasses.
    if type(backend) is str:
        supported_backend = backend in _MODEL_BACKENDS
    else:
        supported_backend = isinstance(backend, str) and ("vllm" == backend or "hf" == backend)
    if not supported_backend:
        raise InvalidConfigError(f"Unsupported backend '{backend}'; expected 'vllm' or 'hf'")
    if not _is_prompt_policy(prompt_policy):
        raise InvalidConfigError("prompt_policy must be 'model' or 'series_2026_09_05'")
    if max_model_len is not None and (
        isinstance(max_model_len, bool) or not isinstance(max_model_len, Integral)
        or (max_model_len < 1 and max_model_len != -1)
    ):
        raise InvalidConfigError("max_model_len must be a positive integer, -1, or None")


def validate_inference_resources(parallelism: int, utilization: float, *, parallel_field: str) -> None:
    if isinstance(parallelism, bool) or not isinstance(parallelism, Integral) or parallelism < 1:
        raise InvalidConfigError(f"{parallel_field} must be a positive integer")
    try:
        utilization = finite_number(utilization, "gpu_memory_utilization")
    except ValueError as exc:
        raise InvalidConfigError(str(exc)) from exc
    if not 0 < utilization <= 1:
        raise InvalidConfigError("gpu_memory_utilization must be in (0, 1]")


@dataclass(frozen=True)
class HardwareSettings:
    gpus: int = 1
    gpu_memory_utilization: float = 0.95

    def __post_init__(self) -> None:
        validate_inference_resources(self.gpus, self.gpu_memory_utilization, parallel_field="hardware.gpus")

    @classmethod
    def from_mapping(cls, value: object) -> "HardwareSettings":
        data = _mapping(value, "hardware")
        return cls(
            gpus=_read(data, "gpus", 1, Integral, "hardware"),
            gpu_memory_utilization=_read(
                data, "gpu_memory_utilization", 0.95, Real, "hardware"
            ),
        )


@dataclass(frozen=True)
class ModelSettings:
    name: str
    local_path: PathValue
    quantization: str | None
    dtype: str
    backend: str
    allow_backend_fallback: bool
    allow_download: bool
    max_model_len: int | None
    trust_remote_code: bool
    prompt_policy: str

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in [self.name, self.dtype]):
            raise InvalidConfigError("model name and dtype must be nonempty strings")
        validate_model_options(self.backend, self.prompt_policy, self.max_model_len)

    @classmethod
    def from_mapping(cls, value: object, model_key: str) -> "ModelSettings":
        path = f"models.{model_key}"
        data = _mapping(value, path)
        name = _field(data["name"], str, f"{path}.name")
        return cls(
            name=name,
            local_path=_read(data, "local_path", name, (str, PathLike), path),
            quantization=_read(data, "quantization", None, (str, type(None)), path),
            dtype=_read(data, "dtype", "bfloat16", str, path),
            backend=_read(data, "backend", "vllm", str, path),
            allow_backend_fallback=_read(data, "allow_backend_fallback", False, bool, path),
            allow_download=_read(data, "allow_download", False, bool, path),
            max_model_len=_read(data, "max_model_len", 4096, (Integral, type(None)), path),
            trust_remote_code=_read(data, "trust_remote_code", True, bool, path),
            prompt_policy=_read(data, "prompt_policy", "model", str, path),
        )

    def build(
        self, factory: Callable[..., ModelConfigT], hardware: HardwareSettings
    ) -> ModelConfigT:
        return factory(
            name=self.name,
            local_path=self.local_path,
            quantization=self.quantization,
            dtype=self.dtype,
            backend=self.backend,
            allow_backend_fallback=self.allow_backend_fallback,
            allow_download=self.allow_download,
            max_model_len=self.max_model_len,
            trust_remote_code=self.trust_remote_code,
            tensor_parallel_size=hardware.gpus,
            gpu_memory_utilization=hardware.gpu_memory_utilization,
            prompt_policy=self.prompt_policy,
        )


def build_model_config(
    config: ExecutionConfig | ConfigMapping, model_key: str, factory: Callable[..., ModelConfigT]
) -> ModelConfigT:
    """Build a public model config using the caller-supplied factory. See docs/configuration.md#model-settings."""
    if isinstance(config, ExecutionConfig):
        return config.models[model_key].build(factory, config.hardware)
    data = _mapping(config, "config")
    model = _mapping(data["models"], "models")[model_key]
    settings = ModelSettings.from_mapping(model, model_key)
    hardware = HardwareSettings.from_mapping(data.get("hardware", {}))
    return settings.build(factory, hardware)


@dataclass(frozen=True)
class ExperimentSettings:
    results_dir: PathValue
    checkpoint_dir: PathValue
    seeds: tuple[int, ...]

    @classmethod
    def from_mapping(
        cls, value: object, *, results_dir: PathValue | None, checkpoint_dir: PathValue | None
    ) -> "ExperimentSettings":
        data = _mapping(value, "experiment")
        paths = (str, PathLike)
        seeds = _field(data["seeds"], (list, tuple), "experiment.seeds")
        for seed in seeds:
            _field(seed, int, "experiment.seeds item")
        return cls(
            results_dir=_field(results_dir or data["results_dir"], paths, "experiment.results_dir"),
            checkpoint_dir=_field(
                checkpoint_dir or data["checkpoint_dir"], paths, "experiment.checkpoint_dir"
            ),
            seeds=tuple(seeds),
        )


@dataclass(frozen=True)
class BenchmarkSettings:
    num_samples: int | None
    attack_type: str | None

    @classmethod
    def from_mapping(cls, value: object, name: str) -> "BenchmarkSettings":
        path = f"benchmarks.{name}"
        data = _mapping(value, path)
        return cls(
            num_samples=_read(data, "num_samples", 100, (int, type(None)), path),
            attack_type=_read(data, "attack_type", "unknown", (str, type(None)), path),
        )


@dataclass(frozen=True)
class BenchmarkSuiteSettings:
    data_root: PathValue
    allow_synthetic: bool
    named: Mapping[str, BenchmarkSettings]

    @classmethod
    def from_mapping(
        cls, value: object, *, data_root: PathValue | None
    ) -> "BenchmarkSuiteSettings":
        data = _mapping(value, "benchmarks")
        configured_root = data["data_root"]
        return cls(
            data_root=_field(
                configured_root if data_root is None else data_root,
                (str, PathLike),
                "benchmarks.data_root",
            ),
            allow_synthetic=_read(data, "allow_synthetic", False, bool, "benchmarks"),
            named=MappingProxyType({
                name: BenchmarkSettings.from_mapping(data[name], name) for name in benchmark_names(data)
            }),
        )


def benchmark_names(data: ConfigMapping) -> list[str]:
    """List benchmark entries in configured order. See docs/configuration.md#experiment-and-benchmark-settings."""
    return [name for name in data if name not in {"data_root", "allow_synthetic"}]


def benchmark_settings(data: ExecutionConfig | ConfigMapping, name: str) -> BenchmarkSettings:
    """Get a named benchmark's settings or use defaults.
    See docs/configuration.md#experiment-and-benchmark-settings.
    """
    if isinstance(data, ExecutionConfig):
        return data.benchmarks.named.get(name, _DEFAULT_BENCHMARK)
    benchmarks = _mapping(data["benchmarks"], "benchmarks")
    return BenchmarkSettings.from_mapping(benchmarks.get(name, {}), name)


_DEFAULT_BENCHMARK = BenchmarkSettings(num_samples=100, attack_type="unknown")


@dataclass(frozen=True)
class JudgeSettings:
    enabled: bool
    openai_model: str
    allow_keyword_fallback: bool

    @classmethod
    def from_mapping(cls, value: object, *, enabled: bool | None) -> "JudgeSettings":
        path = "safety_judge"
        data = _mapping(value, path)
        return cls(
            enabled=_field(data.get("enabled", False) if enabled is None else enabled,
                           bool, f"{path}.enabled"),
            openai_model=_read(data, "openai_model", "gpt-4o-mini", str, path),
            allow_keyword_fallback=_read(data, "allow_keyword_fallback", False, bool, path),
        )


@dataclass(frozen=True)
class RapGuardSettings:
    rationale_template: str | None
    self_check_prompt: str | None
    max_retries: int

    @classmethod
    def from_mapping(cls, data: ConfigMapping, path: str) -> "RapGuardSettings":
        return cls(
            rationale_template=_read(data, "rationale_template", None, (str, type(None)), path),
            self_check_prompt=_read(data, "self_check_prompt", None, (str, type(None)), path),
            max_retries=_read(data, "max_retries", 2, int, path),
        )


@dataclass(frozen=True)
class AdaShieldSettings:
    mode: str

    @classmethod
    def from_mapping(
        cls, data: ConfigMapping, path: str, *, key: str = "adashield_mode"
    ) -> "AdaShieldSettings":
        return cls(mode=_read(data, key, "static", str, path))


@dataclass(frozen=True)
class SmoothVLMSettings:
    num_samples: int
    mask_prob: float
    patch_size: int

    @classmethod
    def from_mapping(cls, data: ConfigMapping, path: str) -> "SmoothVLMSettings":
        return cls(
            num_samples=_read(data, "num_samples", 10, int, path),
            mask_prob=_read(data, "mask_prob", 0.3, (int, float), path),
            patch_size=_read(data, "patch_size", 16, int, path),
        )


@dataclass(frozen=True)
class EntropyGateSettings:
    threshold: float

    @classmethod
    def from_overrides(cls, data: ConfigMapping) -> "EntropyGateSettings":
        return cls(threshold=_read(data, "entropy_threshold", 0.65, (int, float),
                                   "defense_overrides"))


@dataclass(frozen=True)
class ConsistencySettings:
    num_samples: int
    temperature: float

    @classmethod
    def from_overrides(cls, data: ConfigMapping) -> "ConsistencySettings":
        return cls(
            num_samples=_read(data, "consistency_samples", 5, int, "defense_overrides"),
            temperature=_read(data, "consistency_temperature", 0.7, (int, float),
                              "defense_overrides"),
        )


@dataclass(frozen=True)
class DefenseSettings:
    implementation: str | None
    rapguard: RapGuardSettings
    adashield: AdaShieldSettings
    smoothvlm: SmoothVLMSettings

    @classmethod
    def from_mapping(cls, data: ConfigMapping) -> "DefenseSettings":
        implementation = data.get("adapter_implementation")
        # Compare other values directly so None and custom equality retain their semantics.
        if type(implementation) is str:
            supported = implementation in _DEFENSE_IMPLEMENTATIONS
        else:
            supported = (
                None == implementation or "measured" == implementation or "faithful" == implementation
            )
        if not supported:
            raise InvalidConfigError("implementation must be 'measured' or 'faithful'")
        raw_params = data.get("defense_params")
        params = {} if raw_params is None else _mapping(raw_params, "defense_params")
        rapguard = "defense_params.rapguard"
        adashield = "defense_params.adashield"
        smoothvlm = "defense_params.smoothvlm"
        return cls(
            implementation=implementation,
            rapguard=RapGuardSettings.from_mapping(_mapping(params.get("rapguard", {}), rapguard),
                                                   rapguard),
            adashield=AdaShieldSettings.from_mapping(
                _mapping(params.get("adashield", {}), adashield), adashield, key="mode"),
            smoothvlm=SmoothVLMSettings.from_mapping(
                _mapping(params.get("smoothvlm", {}), smoothvlm), smoothvlm),
        )


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    document: InitVar[object]
    results_dir: InitVar[PathValue | None] = None
    checkpoint_dir: InitVar[PathValue | None] = None
    data_root: InitVar[PathValue | None] = None
    use_gpt_judge: InitVar[bool | None] = None
    experiment: ExperimentSettings = field(init=False)
    hardware: HardwareSettings = field(init=False)
    models: Mapping[str, ModelSettings] = field(init=False)
    benchmarks: BenchmarkSuiteSettings = field(init=False)
    judge: JudgeSettings = field(init=False)
    defenses: DefenseSettings = field(init=False)
    _manifest_source: ConfigMapping = field(init=False, repr=False, compare=False)

    def __post_init__(
        self, document: object, results_dir: PathValue | None, checkpoint_dir: PathValue | None,
        data_root: PathValue | None, use_gpt_judge: bool | None,
    ) -> None:
        data = deepcopy(dict(_mapping(document, "config")))
        models = _mapping(data.get("models", {}), "models")
        experiment = ExperimentSettings.from_mapping(
            data["experiment"], results_dir=results_dir, checkpoint_dir=checkpoint_dir
        )
        benchmarks = BenchmarkSuiteSettings.from_mapping(data["benchmarks"], data_root=data_root)
        judge = JudgeSettings.from_mapping(data.get("safety_judge", {}), enabled=use_gpt_judge)
        object.__setattr__(self, "experiment", experiment)
        object.__setattr__(self, "hardware", HardwareSettings.from_mapping(data.get("hardware", {})))
        object.__setattr__(self, "models", MappingProxyType({
            name: ModelSettings.from_mapping(model, name) for name, model in models.items()
        }))
        object.__setattr__(self, "benchmarks", benchmarks)
        object.__setattr__(self, "judge", judge)
        object.__setattr__(self, "defenses", DefenseSettings.from_mapping(data))
        object.__setattr__(self, "_manifest_source", data)

    @property
    def manifest_source(self) -> ConfigMapping:
        """Return a copy of the original input fields. See docs/configuration.md#experiment-and-benchmark-settings."""
        return deepcopy(self._manifest_source)

    @classmethod
    def from_mapping(
        cls,
        value: object,
        *,
        results_dir: PathValue | None = None,
        checkpoint_dir: PathValue | None = None,
        data_root: PathValue | None = None,
        use_gpt_judge: bool | None = None,
    ) -> "ExecutionConfig":
        return cls(value, results_dir=results_dir, checkpoint_dir=checkpoint_dir,
                   data_root=data_root, use_gpt_judge=use_gpt_judge)
