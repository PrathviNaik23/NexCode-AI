"""Explicit repair-planning, provider, and candidate-patch errors."""


class RepairError(ValueError):
    """Base class for expected repair-engine failures."""


class RepairPlanningError(RepairError):
    pass


class InvalidRepairRequestError(RepairError):
    pass


class RepairProviderError(RepairError):
    pass


class PatchParseError(RepairError):
    pass


class PatchSchemaError(RepairError):
    pass


class PatchValidationError(RepairError):
    pass
