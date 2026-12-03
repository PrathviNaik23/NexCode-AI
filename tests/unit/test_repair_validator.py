import hashlib

from intelligence.repair_engine import (
    GeneratedPatch, PatchFile, PatchHunk, PatchOperation, PatchValidationStatus,
    RepairActionType, validate_patch,
)
from repair_helpers import ORIGINAL, make_context, make_patch


def test_validator_checks_hunk_hash_and_does_not_modify_file(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    patch = make_patch(request)
    original = (tmp_path / "app/service.py").read_bytes()
    result = validate_patch(patch, request, tmp_path)
    assert result.status is PatchValidationStatus.VALID
    assert result.applied is False
    assert result.original_hashes == {"app/service.py": hashlib.sha256(original).hexdigest()}
    assert (tmp_path / "app/service.py").read_bytes() == original


def test_validator_rejects_unplanned_path_and_identity_mismatch(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    patch = make_patch(request)
    mismatch = patch.model_copy(update={"diagnosis_id": "0" * 64})
    assert validate_patch(mismatch, request, tmp_path).status is PatchValidationStatus.REJECTED

    outside = patch.model_copy(update={
        "files": [patch.files[0].model_copy(update={"file_path": "tests/test_service.py"})],
    })
    result = validate_patch(outside, request, tmp_path)
    assert result.status is PatchValidationStatus.REJECTED


def test_validator_rejects_python_syntax_error_without_executing_candidate(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    patch = make_patch(request, replacement="    return (\n")
    result = validate_patch(patch, request, tmp_path)
    assert result.status is PatchValidationStatus.INVALID
    assert "syntax is invalid" in result.reasons[0]
    assert (tmp_path / "app/service.py").read_text() == ORIGINAL


def test_validator_rejects_new_static_security_finding(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    patch = make_patch(request, replacement="    return eval('value')\n")
    result = validate_patch(patch, request, tmp_path)
    assert result.status is PatchValidationStatus.INVALID
    assert "security findings" in result.reasons[0]
    assert (tmp_path / "app/service.py").read_text() == ORIGINAL


def test_validator_rejects_symlink_escape(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    external = tmp_path.parent / "outside.py"
    external.write_text(ORIGINAL, encoding="utf-8")
    link = tmp_path / "app" / "service.py"
    link.unlink()
    link.symlink_to(external)
    result = validate_patch(make_patch(request), request, tmp_path)
    assert result.status is PatchValidationStatus.REJECTED
    assert "symbolic link" in result.reasons[0]


def test_validator_binds_candidate_to_analyzed_repository(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    other = tmp_path.parent / f"{tmp_path.name}-other"
    (other / "app").mkdir(parents=True)
    (other / "app/service.py").write_text(ORIGINAL, encoding="utf-8")
    result = validate_patch(make_patch(request), request, other)
    assert result.status is PatchValidationStatus.REJECTED
    assert "does not match the analyzed repository" in result.reasons[0]
