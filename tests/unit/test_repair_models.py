import pytest
from pydantic import ValidationError

from intelligence.repair_engine import (
    PatchFile, PatchHunk, PatchOperation, RepairActionType, RepairLocation,
)


@pytest.mark.parametrize("path", ["/etc/passwd", "../../secret.py", "../outside/file.py",
                                   "C:\\Windows\\system.ini", "C:relative.py",
                                   "\\\\server\\share\\file.py", "bad\x00path.py",
                                   "app/file.py:stream", "app/CON.txt"])
def test_patch_paths_reject_absolute_traversal_windows_and_nul(path):
    with pytest.raises(ValidationError):
        PatchFile(file_path=path, operation=RepairActionType.ADD_FILE, new_file_content="text")
    with pytest.raises(ValidationError):
        RepairLocation(file_path=path)


def test_patch_models_are_strict_and_operation_shapes_are_checked():
    with pytest.raises(ValidationError):
        PatchHunk(operation=PatchOperation.REPLACE, start_line=1, end_line=1,
                  expected_text="old\n", replacement_text="new\n", surprise="field")
    with pytest.raises(ValidationError):
        PatchFile(file_path="app/x.py", operation=RepairActionType.ADD_FILE)
    with pytest.raises(ValidationError):
        PatchHunk(operation="move", start_line=1, end_line=1)


def test_patch_serialization_preserves_structured_hunks(tmp_path):
    from repair_helpers import make_context, make_patch

    _, _, _, _, request = make_context(tmp_path)
    patch = make_patch(request)
    restored = type(patch).model_validate_json(patch.model_dump_json())
    assert restored == patch
    assert restored.files[0].hunks[0].operation is PatchOperation.REPLACE
