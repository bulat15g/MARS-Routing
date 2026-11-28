"""Format optional measurements and seed-qualified filenames. See docs/architecture.md#helper-map."""


def optional_decimal(value, places: int) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def seeded_file_stem(*parts: str, seed: int) -> str:
    prefix = "__".join(f"{part}" for part in parts)
    return f"{prefix}__seed{seed}"
