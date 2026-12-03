import pytest

from intelligence.repair_engine import RepairPlanningError, build_repair_request, create_repair_plan
from repair_helpers import make_context


def test_planner_creates_explicit_deterministic_plan_without_source_code(tmp_path):
    diagnosis, diagnosis_request, report, first, repair_request = make_context(tmp_path)
    second = create_repair_plan(diagnosis, diagnosis_request, report)
    assert first == second
    assert first.affected_files == ["app/service.py"]
    assert first.actions[0].action_type.value == "modify_file"
    assert first.actions[0].expected_behavior
    assert first.actions[0].recommended_tests
    assert "return value + 2" not in first.model_dump_json()
    assert repair_request.allowed_files == first.affected_files
    assert len(repair_request.evidence) == 1


def test_planner_requires_a_scanned_evidence_backed_file(tmp_path):
    diagnosis, diagnosis_request, report, _, _ = make_context(tmp_path)
    bad = diagnosis.model_copy(update={
        "root_cause": diagnosis.root_cause.model_copy(update={
            "affected_locations": [diagnosis.root_cause.affected_locations[0].model_copy(
                update={"file_path": "outside.py"})],
        }),
    })
    with pytest.raises(RepairPlanningError):
        create_repair_plan(bad, diagnosis_request, report)


def test_repair_request_contains_only_cited_evidence(tmp_path):
    _, _, _, plan, request = make_context(tmp_path)
    assert {item.evidence_id for item in request.evidence} == set(plan.evidence_references)
    assert request.allowed_files == plan.affected_files
