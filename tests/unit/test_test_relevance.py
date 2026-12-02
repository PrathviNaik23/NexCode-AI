from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.impact_engine.models import ImpactAnalysis, ImpactKind, ImpactedModule
from intelligence.bug_engine.models import BugCategory, BugConfidence, BugFinding, BugSeverity
from intelligence.security_engine.models import SecurityCategory, SecurityConfidence, SecurityFinding, SecuritySeverity
from intelligence.test_engine import (
    TestRelevanceReason,
    analyze_test_file,
    find_relevant_tests,
)


def cases():
    project = {
        "app/orders.py": "from app.db import query\ndef create_order(): return query()\n",
        "app/db.py": "def query(): pass\n",
    }
    source = """from app.orders import create_order
from app.db import query
def test_order():
    create_order()
def test_database():
    query()
"""
    result = analyze_test_file(source, "tests/test_orders.py", project_sources=project)
    return project, result.tests


def test_direct_function_and_module_import_signals_have_explanations():
    _project, tests = cases()
    ranked = find_relevant_tests(tests, target_modules=["app.orders"], target_function="create_order")
    assert ranked[0].test_id.endswith("test_order@L3")
    assert ranked[0].score >= 55
    assert TestRelevanceReason.DIRECT_TARGET in ranked[0].reasons
    assert TestRelevanceReason.IMPORTED_TARGET in ranked[0].reasons
    assert ranked[0].score == sum(item.points for item in ranked[0].score_breakdown)


def test_dependency_and_impacted_module_signals_are_combined_and_sorted():
    _project, tests = cases()
    graph = DependencyGraph()
    graph.add_edge("app.orders", "app.db")
    impact = ImpactAnalysis(
        changed_module="app.orders",
        direct_dependents=[ImpactedModule(
            module_name="app.api", impact_kind=ImpactKind.DIRECT, distance=1
        )],
        transitive_dependents=[],
        all_impacted_modules=[ImpactedModule(
            module_name="app.api", impact_kind=ImpactKind.DIRECT, distance=1
        )],
    )
    ranked = find_relevant_tests(
        tests, target_modules=["app.orders"], dependency_graph=graph, impact_analysis=impact
    )
    database = next(item for item in ranked if item.test_id.endswith("test_database@L5"))
    assert TestRelevanceReason.DEPENDENCY_TARGET in database.reasons
    assert ranked == sorted(ranked, key=lambda item: (-item.score, item.test_id))


def test_finding_location_matches_bug_and_security_models():
    project, tests = cases()
    bug = BugFinding(
        rule_id="PY001", severity=BugSeverity.MEDIUM, category=BugCategory.CORRECTNESS,
        message="finding", relative_file_path="app/orders.py", line_number=2,
        column_offset=0, confidence=BugConfidence.HIGH, symbol_name="create_order",
    )
    security = SecurityFinding(
        rule_id="SEC001", severity=SecuritySeverity.HIGH, category=SecurityCategory.CODE_EXECUTION,
        message="security finding", relative_file_path="app/orders.py", line_number=2,
        column_offset=0, confidence=SecurityConfidence.HIGH,
    )
    paths = {"app.orders": "app/orders.py", "app.db": "app/db.py"}
    for finding in (bug, security):
        ranked = find_relevant_tests(tests, findings=[finding], module_file_paths=paths)
        order = next(item for item in ranked if item.test_id.endswith("test_order@L3"))
        assert TestRelevanceReason.FINDING_LOCATION_MATCH in order.reasons
        assert order.matched_targets


def test_same_module_signal_is_weak_and_unrelated_tests_are_omitted():
    _project, tests = cases()
    unrelated = analyze_test_file("def test_unrelated(): pass\n", "tests/test_other.py").tests[0]
    ranked = find_relevant_tests([*tests, unrelated], target_modules=["app.orders"])
    assert all(item.test_id != unrelated.test_id for item in ranked)
    assert any(TestRelevanceReason.SAME_MODULE in item.reasons for item in ranked)
