
import ast

import pytest

from intelligence.security_engine import (
    SecurityAnalysisError,
    SecurityCategory,
    SecurityConfidence,
    SecurityDetector,
    SecurityFinding,
    SecuritySeverity,
)


def test_default_rules_registered_in_stable_order():
    detector = SecurityDetector()

    assert [rule.rule_id for rule in detector.rules] == [
        f"SEC{i:03}" for i in range(1, 16)
    ]


class CustomSecurityRule:
    rule_id = "CUSTOM001"
    severity = SecuritySeverity.LOW
    category = SecurityCategory.GENERAL_SECURITY
    confidence = SecurityConfidence.MEDIUM
    description = "custom rule"
    remediation = "review the custom pattern"

    def analyze(self, module, relative_file_path):
        node = module.body[0]

        return [
            SecurityFinding(
                rule_id=self.rule_id,
                severity=self.severity,
                category=self.category,
                message="custom finding",
                relative_file_path=relative_file_path,
                line_number=node.lineno,
                column_offset=node.col_offset,
                evidence="pass",
                confidence=self.confidence,
                remediation=self.remediation,
            )
        ]


def test_custom_rule_registration_and_execution():
    detector = SecurityDetector(rules=[])
    detector.register_rule(CustomSecurityRule())

    assert (
        detector.analyze(ast.parse("pass\n"), "x.py")[0].rule_id
        == "CUSTOM001"
    )


def test_duplicate_rule_ids_and_invalid_rule_registration_rejected():
    with pytest.raises(SecurityAnalysisError, match="duplicate rule ID"):
        SecurityDetector(
            rules=[CustomSecurityRule(), CustomSecurityRule()]
        )

    with pytest.raises(SecurityAnalysisError, match="rule must provide"):
        SecurityDetector(rules=[object()])


def test_deterministic_order_and_duplicate_finding_elimination():
    class DuplicateRule(CustomSecurityRule):
        rule_id = "CUSTOM002"

        def analyze(self, module, relative_file_path):
            original = super().analyze(module, relative_file_path)[0]

            return [
                original,
                original.model_copy(update={"message": "alternate"}),
            ]

    result = SecurityDetector(rules=[DuplicateRule()]).analyze(
        ast.parse("pass\n"),
        "x.py",
    )

    assert len(result) == 1
    assert result[0].message == "alternate"


def test_invalid_ast_path_and_rule_output_are_domain_errors():
    detector = SecurityDetector(rules=[])

    with pytest.raises(SecurityAnalysisError, match="ast.Module"):
        detector.analyze(object(), "x.py")

    with pytest.raises(SecurityAnalysisError, match="malformed AST"):
        detector.analyze(
            ast.Module(body=[object()], type_ignores=[]),
            "x.py",
        )

    with pytest.raises(SecurityAnalysisError, match="relative"):
        detector.analyze(ast.parse("pass"), "../x.py")


def test_rule_cannot_emit_inconsistent_metadata():
    class BadRule(CustomSecurityRule):
        rule_id = "CUSTOM003"

        def analyze(self, module, relative_file_path):
            result = super().analyze(module, relative_file_path)[0]

            return [
                result.model_copy(
                    update={"relative_file_path": "other.py"}
                )
            ]

    with pytest.raises(SecurityAnalysisError, match="mismatched file"):
        SecurityDetector(rules=[BadRule()]).analyze(
            ast.parse("pass"),
            "x.py",
        )


@pytest.mark.parametrize(
    "source",
    [
        "def greet(*, name):\n    return name\n",
        'defaults = {"role": "user"}\ndata = {**defaults, "name": "Prathvi"}\n',
    ],
)
def test_accepts_valid_optional_ast_entries(source):
    module = ast.parse(source)
    detector = SecurityDetector(rules=[])

    assert detector.analyze(module, "valid.py") == []
