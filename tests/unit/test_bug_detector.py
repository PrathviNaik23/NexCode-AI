
import ast

import pytest

from intelligence.bug_engine import (
    BugAnalysisError,
    BugCategory,
    BugConfidence,
    BugDetector,
    BugFinding,
    BugSeverity,
)
from intelligence.bug_engine.rules import BugRule


def test_default_rules_are_registered_in_stable_order():
    detector = BugDetector()
    assert [rule.rule_id for rule in detector.rules] == [
        f"PY{index:03}" for index in range(1, 11)
    ]


class CustomRule:
    rule_id = "CUSTOM001"
    severity = BugSeverity.LOW
    category = BugCategory.CODE_QUALITY
    description = "custom test rule"

    def analyze(self, module, relative_file_path):
        node = module.body[0]

        return [
            BugFinding(
                rule_id=self.rule_id,
                severity=self.severity,
                category=self.category,
                message="custom",
                relative_file_path=relative_file_path,
                line_number=node.lineno,
                column_offset=node.col_offset,
                evidence="custom",
                confidence=BugConfidence.HIGH,
            )
        ]


def test_custom_rule_can_be_registered_and_run():
    detector = BugDetector(rules=[])
    detector.register_rule(CustomRule())

    assert detector.analyze(ast.parse("pass\n"), "x.py")[0].message == "custom"


def test_duplicate_rule_ids_are_rejected():
    detector = BugDetector(rules=[CustomRule()])

    with pytest.raises(BugAnalysisError, match="duplicate rule ID"):
        detector.register_rule(CustomRule())


def test_findings_are_sorted_and_exact_duplicates_are_removed():
    class DuplicateRule(CustomRule):
        rule_id = "CUSTOM002"

        def analyze(self, module, relative_file_path):
            findings = super().analyze(module, relative_file_path)
            return [findings[0], findings[0]]

    module = ast.parse("pass\npass\n")
    detector = BugDetector(rules=[DuplicateRule()])
    result = detector.analyze(module, "z.py")

    assert len(result) == 1


def test_same_rule_and_location_is_deduplicated_even_with_different_message():
    class SameLocationRule(CustomRule):
        rule_id = "CUSTOM003"

        def analyze(self, module, relative_file_path):
            original = super().analyze(module, relative_file_path)[0]

            return [
                original,
                original.model_copy(update={"message": "another message"}),
            ]

    result = BugDetector(rules=[SameLocationRule()]).analyze(
        ast.parse("pass\n"),
        "x.py",
    )

    assert len(result) == 1
    assert result[0].message == "another message"


def test_invalid_registration_ast_findings_and_paths_are_rejected():
    detector = BugDetector(rules=[])

    with pytest.raises(BugAnalysisError, match="rule must provide"):
        detector.register_rule(object())

    with pytest.raises(BugAnalysisError, match="duplicate rule ID"):
        BugDetector(rules=[CustomRule(), CustomRule()])

    with pytest.raises(BugAnalysisError, match="ast.Module"):
        detector.analyze(object(), "x.py")

    with pytest.raises(BugAnalysisError, match="malformed AST"):
        detector.analyze(
            ast.Module(body=[object()], type_ignores=[]),
            "x.py",
        )

    with pytest.raises(BugAnalysisError, match="relative"):
        detector.analyze(ast.parse("pass"), "../x.py")


@pytest.mark.parametrize(
    "source",
    [
        "def greet(*, name):\n    return name\n",
        'defaults = {"role": "user"}\ndata = {**defaults, "name": "Prathvi"}\n',
    ],
)
def test_accepts_valid_optional_ast_entries(source):
    module = ast.parse(source)
    detector = BugDetector(rules=[])

    assert detector.analyze(module, "valid.py") == []
