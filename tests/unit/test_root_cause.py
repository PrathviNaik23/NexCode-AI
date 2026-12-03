from intelligence.ast_engine.models import ClassInfo, CodeIntelligence, FunctionInfo, ModuleInfo
from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.failure_engine import (
    ChangedCodeLocation, FailureConfidence, FailureEvidenceType, parse_traceback,
    rank_root_causes,
)
from intelligence.impact_engine import analyze_module_impact
from intelligence.risk_engine.models import CodeChange
from intelligence.test_engine.models import (
    TestCaseInfo, TestConfidence, TestFramework, TestTarget, TestType,
)


def test_traceback_target_dependency_impact_and_change_candidates(tmp_path):
    (tmp_path / "app").mkdir(); (tmp_path / "app/service.py").write_text("def run():\n    return 1\n")
    (tmp_path / "app/repository.py").write_text("def get():\n    return None\n")
    (tmp_path / "app/database.py").write_text("def query():\n    return None\n")
    (tmp_path / "tests").mkdir(); (tmp_path / "tests/test_service.py").write_text("def test_run(): pass\n")
    test = TestCaseInfo(test_id="tests/test_service.py::test_run@L1", file_path="tests/test_service.py", module_name="tests.test_service", test_name="test_run", test_type=TestType.UNIT, framework=TestFramework.PYTEST, line_number=1,
        targets=[TestTarget(module_name="app.service", file_path="app/service.py", function_name="run", confidence=TestConfidence.HIGH, line_number=1)])
    graph = DependencyGraph(module_file_paths={"app.service": "app/service.py", "app.repository": "app/repository.py", "app.database": "app/database.py"})
    graph.add_edge("app.service", "app.repository")
    graph.add_edge("app.repository", "app.database")
    impact = analyze_module_impact(graph, "app.database")
    ci = CodeIntelligence(repository_path=str(tmp_path), modules=[
        ModuleInfo(relative_file_path="app/service.py", module_name="app.service", functions=[FunctionInfo(name="run", line_number=1, end_line_number=2)]),
        ModuleInfo(relative_file_path="app/repository.py", module_name="app.repository", functions=[FunctionInfo(name="get", line_number=1, end_line_number=2)]),
        ModuleInfo(relative_file_path="app/database.py", module_name="app.database", functions=[FunctionInfo(name="query", line_number=1, end_line_number=2)]),
    ])
    trace = parse_traceback(f"Traceback (most recent call last):\n  File '{tmp_path}/app/service.py', line 2, in run\nValueError: bad\n")
    candidates = rank_root_causes(trace, repository_root=tmp_path, test_case=test,
        dependency_graph=graph, impact_analysis=impact, code_intelligence=ci,
        changed_code=CodeChange(changed_module="app.service", changed_file="app/service.py"),
        changed_locations=[ChangedCodeLocation(file_path="app/service.py", start_line=2, end_line=2)])
    assert candidates[0].file_path == "app/service.py"
    types = {item.evidence_type for item in candidates[0].evidence}
    assert FailureEvidenceType.TRACEBACK_LOCATION in types
    assert FailureEvidenceType.CHANGED_CODE in types
    repository = next(item for item in candidates if item.module_name == "app.repository")
    assert FailureEvidenceType.DIRECT_DEPENDENCY in {item.evidence_type for item in repository.evidence}
    assert any(FailureEvidenceType.IMPACTED_MODULE in {e.evidence_type for e in item.evidence} for item in candidates)
    database = next(item for item in candidates if item.module_name == "app.database")
    assert FailureEvidenceType.TRANSITIVE_DEPENDENCY in {item.evidence_type for item in database.evidence}
    assert candidates == rank_root_causes(trace, repository_root=tmp_path, test_case=test,
        dependency_graph=graph, impact_analysis=impact, code_intelligence=ci,
        changed_code=CodeChange(changed_module="app.service", changed_file="app/service.py"),
        changed_locations=[ChangedCodeLocation(file_path="app/service.py", start_line=2, end_line=2)])


def test_outside_traceback_and_changed_paths_do_not_become_candidates(tmp_path):
    outside = tmp_path.parent / "outside.py"
    outside.write_text("secret = 'do-not-read'\n")
    trace = parse_traceback(f"Traceback (most recent call last):\n  File '{outside}', line 1, in f\nValueError: x\n")
    candidates = rank_root_causes(trace, repository_root=tmp_path,
        changed_locations=[ChangedCodeLocation(file_path="../outside.py", start_line=1, end_line=1)])
    assert candidates == []
