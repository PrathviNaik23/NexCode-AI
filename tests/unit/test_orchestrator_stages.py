from intelligence.orchestrator import PipelineStage, STAGE_DEFINITIONS, StageSkipped
from intelligence.orchestrator.stages import _is_test_path


def test_stage_names_and_dependency_order_are_explicit():
    assert [item.stage for item in STAGE_DEFINITIONS] == list(PipelineStage)
    assert STAGE_DEFINITIONS[0].fatal is True
    assert STAGE_DEFINITIONS[-2].requires == ("test_analysis",)
    assert STAGE_DEFINITIONS[-1].requires == ("execution_result",)


def test_test_path_selection_matches_conventional_test_layout():
    assert _is_test_path("tests/unit/test_sample.py")
    assert _is_test_path("src/component_test.py")
    assert not _is_test_path("src/component.py")
