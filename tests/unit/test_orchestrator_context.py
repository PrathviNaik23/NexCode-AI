import pytest

from intelligence.orchestrator import PipelineContext, PipelineRequest, PipelineStage, StageResult, StageStatus
from intelligence.orchestrator.models import RepositorySummary, ScannedFileInfo
from intelligence.ast_engine.models import CodeIntelligence


def test_context_normalizes_root_and_stores_typed_stage_results(tmp_path):
    request = PipelineRequest(repository_root=str(tmp_path / ".." / tmp_path.name))
    context = PipelineContext(request)
    assert context.repository_root == tmp_path.resolve()
    repo = RepositorySummary(project_name=tmp_path.name, project_path=str(tmp_path), total_files=1)
    context.set_repository(repo, [ScannedFileInfo(name="a.py", path="a.py", extension=".py", size_bytes=0)])
    context.set_ast({}, CodeIntelligence(repository_path=str(tmp_path), modules=[]))
    assert context.repository == repo
    assert context.scanned_files[0].path == "a.py"
    assert context.code_intelligence is not None
    assert context.stage_results == []
    stage = StageResult(stage=PipelineStage.AST_ANALYSIS, status=StageStatus.COMPLETED, output={"count": 0})
    context.record_stage(stage)
    assert context.get_stage(PipelineStage.AST_ANALYSIS) == stage
    assert context.stage_results == [stage]


def test_context_rejects_wrong_typed_updates_and_escaping_source_symlinks(tmp_path):
    context = PipelineContext(PipelineRequest(repository_root=str(tmp_path)))
    with pytest.raises(TypeError):
        context.set_ast({}, object())
    with pytest.raises(TypeError):
        context.record_stage(object())
    repo = RepositorySummary(project_name="tmp", project_path=str(tmp_path), total_files=1)
    outside = tmp_path.parent / "outside_orchestrator.py"
    outside.write_text("secret = 1\n")
    (tmp_path / "escape.py").symlink_to(outside)
    context.set_repository(repo, [ScannedFileInfo(name="escape.py", path="escape.py", extension=".py", size_bytes=11)])
    assert context.load_python_sources() == {}
    assert context.source_warnings
