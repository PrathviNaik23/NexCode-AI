"""Safe repair planning and read-only candidate patch validation."""
from .errors import (
    InvalidRepairRequestError, PatchParseError, PatchSchemaError,
    PatchValidationError, RepairError, RepairPlanningError, RepairProviderError,
)
from .generator import generate_repair
from .models import (
    GeneratedPatch, PatchFile, PatchHunk, PatchOperation, PatchValidationResult,
    PatchValidationStatus, RepairAction, RepairActionType, RepairConfidence,
    RepairEvidence, RepairLocation, RepairPlan, RepairRequest, RepairResult,
    validate_relative_path,
)
from .patch_parser import parse_generated_patch
from .planner import build_repair_request, create_repair_plan
from .prompt import RepairPrompt, build_repair_prompt
from .provider import FakeRepairProvider, RepairProvider
from .validator import validate_patch

__all__ = [
    "FakeRepairProvider", "GeneratedPatch", "InvalidRepairRequestError", "PatchFile",
    "PatchHunk", "PatchOperation", "PatchParseError", "PatchSchemaError",
    "PatchValidationError", "PatchValidationResult", "PatchValidationStatus",
    "RepairAction", "RepairActionType", "RepairConfidence", "RepairError",
    "RepairEvidence", "RepairLocation", "RepairPlan", "RepairPlanningError",
    "RepairPrompt", "RepairProvider", "RepairProviderError", "RepairRequest",
    "RepairResult", "build_repair_prompt", "build_repair_request", "create_repair_plan",
    "generate_repair", "parse_generated_patch", "validate_patch", "validate_relative_path",
]
