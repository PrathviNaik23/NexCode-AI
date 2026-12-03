from intelligence.orchestrator import (
    PipelineRequest, PipelineStage, PipelineStatus, StageStatus, run_pipeline,
)
import intelligence.test_engine.analyzer as test_analyzer


def _fixture(root, *, failing_test=False):
    (root / "app").mkdir()
    (root / "tests").mkdir()
    (root / "app/service.py").write_text("def calculate(value):\n    return value + 1\n")
    assertion = "assert calculate(1) == 99" if failing_test else "assert calculate(1) == 2"
    (root / "tests/test_service.py").write_text(
        "from app.service import calculate\n\ndef test_calculate():\n    " + assertion + "\n"
    )


def test_full_static_pipeline_is_ordered_safe_and_serializable(tmp_path):
    _fixture(tmp_path)
    request = PipelineRequest(repository_root=str(tmp_path), changed_module="app.service")
    first = run_pipeline(request)
    second = run_pipeline(request)
    assert first.status is PipelineStatus.COMPLETED
    assert [item.stage for item in first.stages] == list(PipelineStage)
    assert first.stages[-2].status is StageStatus.SKIPPED
    assert first.stages[-1].status is StageStatus.SKIPPED
    assert first.stages[0].output["total_files"] == 2
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    assert first.model_dump_json() == second.model_dump_json()


def test_recoverable_impact_failure_is_reported_and_dependents_skip(tmp_path):
    _fixture(tmp_path)
    report = run_pipeline(PipelineRequest(repository_root=str(tmp_path), changed_module="not.present"))
    assert report.status is PipelineStatus.COMPLETED_WITH_ERRORS
    assert report.stages[3].status is StageStatus.FAILED
    assert report.errors and report.errors[0].stage is PipelineStage.IMPACT_ANALYSIS
    assert report.stages[4].status is StageStatus.SKIPPED
    assert report.stages[5].status is StageStatus.COMPLETED


def test_invalid_repository_is_fatal_and_later_stages_are_skipped(tmp_path):
    report = run_pipeline(PipelineRequest(repository_root=str(tmp_path / "missing")))
    assert report.status is PipelineStatus.FAILED
    assert report.stages[0].status is StageStatus.FAILED
    assert all(item.status is StageStatus.SKIPPED for item in report.stages[1:])
    assert report.errors[0].stage is PipelineStage.REPOSITORY_SCAN


def test_execution_is_explicit_and_failures_are_analyzed_without_raw_traceback(tmp_path):
    _fixture(tmp_path, failing_test=True)
    test_id = "tests/test_service.py::test_calculate@L3"
    report = run_pipeline(PipelineRequest(repository_root=str(tmp_path), execution_enabled=True,
                                          test_ids=[test_id], changed_module="app.service"))
    assert report.stages[8].status is StageStatus.COMPLETED
    assert report.stages[9].status is StageStatus.COMPLETED
    execution = report.stages[8].output
    assert "execution_id" not in execution
    assert "stdout" not in execution and "stderr" not in execution
    failure_payload = report.stages[9].output[0]
    assert failure_payload["failure_type"] == "test_failure"
    assert "raw_traceback" not in failure_payload["traceback"]


def test_test_intelligence_reuses_pipeline_ast_without_reparsing(tmp_path, monkeypatch):
    _fixture(tmp_path)

    def unexpected_parse(*args, **kwargs):
        raise AssertionError("test intelligence reparsed an AST already in PipelineContext")

    monkeypatch.setattr(test_analyzer, "parse_source", unexpected_parse)
    report = run_pipeline(PipelineRequest(repository_root=str(tmp_path), changed_module="app.service"))
    assert report.status is PipelineStatus.COMPLETED
    assert report.stages[7].status is StageStatus.COMPLETED
