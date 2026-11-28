"""Define observable selection and execution failures.
See docs/defenses.md#failures-and-partial-results."""


class InvalidInputError(ValueError):
    """Image outside the declared input domain.
    See docs/defenses.md#failures-and-partial-results."""


class InvalidProfileError(ValueError):
    """Missing or invalid protected-model profile.
    See docs/defenses.md#failures-and-partial-results."""


class InvalidConfigError(ValueError):
    """Invalid routing or execution configuration.
    See docs/defenses.md#failures-and-partial-results."""


class InvalidBudgetError(ValueError):
    """Invalid budget or measured route costs.
    See docs/defenses.md#failures-and-partial-results."""


class PipelinePhaseError(ValueError):
    """A failed phase carrying the partial defense result.
    See docs/defenses.md#failures-and-partial-results."""
    phase = ""

    def __init__(self, adapter, result):
        self.adapter = adapter
        self.result = result
        super().__init__(result.error)


class ApplyError(PipelinePhaseError):
    """Failure during pre-generation processing.
    See docs/defenses.md#failures-and-partial-results."""
    phase = "apply"


class GenerationError(PipelinePhaseError):
    """Failure during the generation phase.
    See docs/defenses.md#failures-and-partial-results."""
    phase = "generation"


class PostCheckError(PipelinePhaseError):
    """Failure during post-generation checking.
    See docs/defenses.md#failures-and-partial-results."""
    phase = "post_check"


class RemediationError(PipelinePhaseError):
    """Failure while replacing a flagged answer.
    See docs/defenses.md#failures-and-partial-results."""
    phase = "remediation"
