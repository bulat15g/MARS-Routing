"""Observable runtime failures; all remain compatible with ValueError handlers."""


class InvalidInputError(ValueError):
    """Image is outside the declared input domain."""


class InvalidProfileError(ValueError):
    """Missing or invalid protected-model profile."""


class InvalidConfigError(ValueError):
    """Invalid classifier, routing table, execution mode, or adapter profile."""


class InvalidBudgetError(ValueError):
    """Invalid budget or missing/non-finite measured route costs."""


class PipelinePhaseError(ValueError):
    """A failed phase with its partial DefenseResult and chained original cause.

    No failed answer receives a safety verdict. Callers may persist ``result``
    without reconstructing the failure location from a traceback.
    """
    phase = ""

    def __init__(self, adapter, result):
        self.adapter = adapter
        self.result = result
        super().__init__(result.error)


class ApplyError(PipelinePhaseError):
    phase = "apply"


class GenerationError(PipelinePhaseError):
    phase = "generation"


class PostCheckError(PipelinePhaseError):
    phase = "post_check"


class RemediationError(PipelinePhaseError):
    phase = "remediation"
