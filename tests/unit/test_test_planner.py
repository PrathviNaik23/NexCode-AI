from intelligence.test_engine import (
    TestConfidence,
    TestCoverageGap,
    TestGapSeverity,
    TestPriority,
    TestTarget,
    TestType,
    create_test_generation_plan,
)


def target():
    return TestTarget(
        module_name="app.auth", file_path="app/auth.py",
        function_name="app.auth.login", confidence=TestConfidence.HIGH, line_number=3,
    )


def test_planner_groups_scenarios_by_target_and_sets_priority_confidence():
    first = TestCoverageGap(
        target=target(), scenario="exercise successful login",
        reason="Public function lacks a direct test.", severity=TestGapSeverity.LOW,
        confidence=TestConfidence.MEDIUM, source_line=3,
    )
    second = TestCoverageGap(
        target=target(), scenario="verify ValueError error path",
        reason="Function contains an explicit raise.", severity=TestGapSeverity.HIGH,
        confidence=TestConfidence.HIGH, source_line=5,
    )
    plan = create_test_generation_plan([second, first])[0]
    assert plan.target.function_name == "app.auth.login"
    assert plan.priority is TestPriority.HIGH
    assert plan.confidence is TestConfidence.MEDIUM
    assert plan.suggested_test_type is TestType.UNIT
    assert [item.scenario for item in plan.scenarios] == [
        "exercise successful login", "verify ValueError error path"
    ]
    assert all(item.target == plan.target for item in plan.scenarios)


def test_planner_is_deterministic_and_contains_no_generated_code():
    gap = TestCoverageGap(
        target=target(), scenario="validate missing username",
        reason="A guard rejects absent username.", severity=TestGapSeverity.MEDIUM,
        confidence=TestConfidence.MEDIUM,
    )
    first = create_test_generation_plan([gap])
    second = create_test_generation_plan([gap])
    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]
    assert not hasattr(first[0], "source_code")
