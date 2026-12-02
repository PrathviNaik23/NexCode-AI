import pytest
from pydantic import ValidationError

from intelligence.impact_engine import ImpactAnalysis, ImpactKind, ImpactedModule


def test_impacted_module_validates_distance_and_strict_fields():
    item = ImpactedModule(module_name="pkg.mod", impact_kind=ImpactKind.DIRECT, distance=1)
    assert item.relative_file_path is None
    with pytest.raises(ValidationError):
        ImpactedModule(module_name="pkg.mod", impact_kind=ImpactKind.DIRECT, distance=0)
    with pytest.raises(ValidationError):
        ImpactedModule(module_name="pkg.mod", impact_kind=ImpactKind.DIRECT, distance=True)
    with pytest.raises(ValidationError):
        ImpactedModule(module_name="pkg.mod", impact_kind=ImpactKind.DIRECT, distance=1, extra=1)


def test_impact_analysis_rejects_duplicates_and_inconsistent_lists():
    first = ImpactedModule(module_name="a", impact_kind=ImpactKind.DIRECT, distance=1)
    with pytest.raises(ValidationError, match="duplicate"):
        ImpactAnalysis(
            changed_module="changed",
            direct_dependents=[first, first],
            all_impacted_modules=[first],
        )
    with pytest.raises(ValidationError, match="sorted"):
        ImpactAnalysis(
            changed_module="changed",
            direct_dependents=[
                ImpactedModule(module_name="z", impact_kind=ImpactKind.DIRECT, distance=1),
                ImpactedModule(module_name="a", impact_kind=ImpactKind.DIRECT, distance=1),
            ],
        )


def test_summary_properties_and_serialization_are_stable():
    direct = ImpactedModule(module_name="a", impact_kind=ImpactKind.DIRECT, distance=1)
    indirect = ImpactedModule(module_name="b", impact_kind=ImpactKind.TRANSITIVE, distance=3)
    analysis = ImpactAnalysis(
        changed_module="target",
        direct_dependents=[direct],
        transitive_dependents=[indirect],
        all_impacted_modules=[direct, indirect],
    )
    assert (analysis.direct_count, analysis.transitive_count) == (1, 1)
    assert (analysis.total_count, analysis.maximum_impact_depth) == (2, 3)
    assert analysis.model_dump() == analysis.model_dump()
