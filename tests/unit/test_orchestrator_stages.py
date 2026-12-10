
from intelligence.code_graph.models import FunctionCodeGraphInfo
from intelligence.orchestrator import (
    PipelineRequest,
    PipelineStage,
    STAGE_DEFINITIONS,
    StageSkipped,
    StageStatus,
    run_pipeline,
)
from intelligence.orchestrator.stages import _is_test_path
import intelligence.orchestrator.stages as orchestrator_stages


def test_stage_names_and_dependency_order_are_explicit():
    assert [item.stage for item in STAGE_DEFINITIONS] == list(PipelineStage)
    assert STAGE_DEFINITIONS[0].fatal is True
    assert STAGE_DEFINITIONS[-2].requires == ("test_analysis",)
    assert STAGE_DEFINITIONS[-1].requires == ("execution_result",)


def test_test_path_selection_matches_conventional_test_layout():
    assert _is_test_path("tests/unit/test_sample.py")
    assert _is_test_path("src/component_test.py")
    assert not _is_test_path("src/component.py")


def test_function_graph_stage_analyzes_repository_functions(tmp_path):
    app = tmp_path / "app"
    app.mkdir()

    (app / "service.py").write_text(
        "def calculate(value):\n"
        "    return helper(value)\n\n"
        "def helper(value):\n"
        "    return value + 1\n"
    )

    report = run_pipeline(
        PipelineRequest(repository_root=str(tmp_path))
    )

    stage = next(
        item for item in report.stages
        if item.stage is PipelineStage.FUNCTION_GRAPH_ANALYSIS
    )

    assert stage.status is StageStatus.COMPLETED

    output = stage.output
    assert len(output["nodes"]) == 2
    assert len(output["edges"]) == 1
    assert output["reachability_status"] == "assessed"
    assert output["entry_points"]
    assert output["unreachable_functions"] == []
    assert isinstance(output["dead_code_candidates"], list)
    assert output["limitations"]


def test_function_graph_stage_handles_empty_graph(tmp_path, monkeypatch):
    app = tmp_path / "app"
    app.mkdir()
    (app / "service.py").write_text("VALUE = 10\n")

    empty_graph = FunctionCodeGraphInfo(
        nodes=[],
        edges=[],
        unresolved_calls=[],
    )

    monkeypatch.setattr(
        orchestrator_stages,
        "build_function_graph",
        lambda intelligence: empty_graph,
    )

    report = run_pipeline(
        PipelineRequest(repository_root=str(tmp_path))
    )

    stage = next(
        item for item in report.stages
        if item.stage is PipelineStage.FUNCTION_GRAPH_ANALYSIS
    )

    assert stage.status is StageStatus.COMPLETED
    assert stage.output["nodes"] == []
    assert stage.output["edges"] == []
    assert stage.output["reachability_status"] == "not_applicable_empty_graph"
    assert stage.output["unreachable_functions"] == []
    assert stage.output["dead_code_candidates"] == []


def test_function_graph_stage_handles_graph_without_entry_points(tmp_path):
    app = tmp_path / "app"
    app.mkdir()

    (app / "service.py").write_text(
        "def first():\n"
        "    return second()\n\n"
        "def second():\n"
        "    return first()\n"
    )

    report = run_pipeline(
        PipelineRequest(repository_root=str(tmp_path))
    )

    stage = next(
        item for item in report.stages
        if item.stage is PipelineStage.FUNCTION_GRAPH_ANALYSIS
    )

    assert stage.status is StageStatus.COMPLETED

    output = stage.output
    assert len(output["nodes"]) == 2
    assert len(output["edges"]) == 2
    assert output["entry_points"] == []
    assert output["reachability_status"] == "not_assessed_no_entry_points"
    assert output["unreachable_functions"] is None
    assert output["dead_code_candidates"] is None
