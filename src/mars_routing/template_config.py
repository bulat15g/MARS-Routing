"""Validate the archived defense template catalogue. See docs/configuration.md#defense-settings-and-catalogue."""

from dataclasses import dataclass
from os import PathLike

from mars_routing.errors import InvalidConfigError
from mars_routing.execution_config import DefenseSettings
from mars_routing.helpers.validation import string_keyed_mapping as _section
from mars_routing.helpers.yaml_io import read_yaml as _read_yaml
from mars_routing.route_selection import ROUTE_TO_DEFENSE_ID


_COMPONENT_NAMES = frozenset({"adashield", "rapguard", "smoothvlm"})


def _is_component_name(value: object) -> bool:
    # Equality preserves comparison behavior for str subclasses and other objects.
    if type(value) is str:
        return value in _COMPONENT_NAMES
    return "adashield" == value or "rapguard" == value or "smoothvlm" == value


@dataclass(frozen=True, slots=True)
class DefenseTemplate:
    defense_id: str
    description: str
    components: tuple[str, ...]
    public_runtime_supported: bool
    blocked_reason: str | None

    @classmethod
    def from_mapping(cls, defense_id: str, value: object) -> "DefenseTemplate":
        path = f"defenses.{defense_id}"
        data = _section(value, path)
        description = data.get("description")
        components = data.get("components")
        supported = data.get("public_runtime_supported")
        blocked_reason = data.get("blocked_reason")
        if not isinstance(description, str) or not description:
            raise InvalidConfigError(f"{path}.description must be a nonempty string")
        if (not isinstance(components, list)
                or any(not _is_component_name(component) for component in components)
                or len(components) != len(set(components))):
            raise InvalidConfigError(f"{path}.components must list distinct defense names")
        if not isinstance(supported, bool):
            raise InvalidConfigError(f"{path}.public_runtime_supported must be a boolean")
        if blocked_reason is not None and not isinstance(blocked_reason, str):
            raise InvalidConfigError(f"{path}.blocked_reason must be a string")
        return cls(defense_id, description, tuple(components), supported, blocked_reason)


@dataclass(frozen=True, slots=True)
class TemplateExecutionSettings:
    order: str
    baseline_first: bool
    checkpoint_frequency: int

    @classmethod
    def from_mapping(cls, value: object) -> "TemplateExecutionSettings":
        data = _section(value, "execution")
        order = data.get("order")
        baseline_first = data.get("baseline_first")
        frequency = data.get("checkpoint_frequency")
        if order != "model_first":
            raise InvalidConfigError("execution.order must be 'model_first'")
        if not isinstance(baseline_first, bool):
            raise InvalidConfigError("execution.baseline_first must be a boolean")
        if type(frequency) is not int or frequency < 1:
            raise InvalidConfigError("execution.checkpoint_frequency must be a positive integer")
        return cls(order, baseline_first, frequency)


@dataclass(frozen=True, slots=True)
class DefenseTemplatesConfig:
    templates: tuple[DefenseTemplate, ...]
    parameters: DefenseSettings
    execution: TemplateExecutionSettings

    @classmethod
    def from_mapping(cls, value: object) -> "DefenseTemplatesConfig":
        data = _section(value, "defense template catalogue")
        templates = _section(data.get("defenses"), "defenses")
        if set(templates) != set(ROUTE_TO_DEFENSE_ID.values()):
            raise InvalidConfigError("defenses must contain the complete D0–D7 catalogue")
        return cls(
            templates=tuple(DefenseTemplate.from_mapping(key, item) for key, item in templates.items()),
            parameters=DefenseSettings.from_mapping(data),
            execution=TemplateExecutionSettings.from_mapping(data.get("execution")),
        )


def load_defense_templates(path: str | PathLike[str]) -> DefenseTemplatesConfig:
    """Read archived defense metadata from YAML. See docs/configuration.md#defense-settings-and-catalogue."""
    return DefenseTemplatesConfig.from_mapping(_read_yaml(path))
