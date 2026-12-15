import pytest
from unittest.mock import Mock

from evaluation.benchmark import _retrieve_results
from intelligence.rag.retriever import Retriever


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), "1"])
def test_weight_validator_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        Retriever._validate_weight(value, "weight")


def test_source_weights_require_exact_categories():
    with pytest.raises(ValueError, match="exactly"):
        Retriever._validate_source_weights({"implementation": 1.0})


def test_default_source_weights_preserve_existing_values():
    assert Retriever._validate_source_weights(None) == {
        "implementation": 1.0,
        "test": 0.90,
        "diagnostic": 0.80,
    }


def test_weighted_hybrid_parameters_are_forwarded():
    retriever = Mock()
    expected = [Mock()]
    retriever.retrieve_hybrid_text.return_value = expected

    actual = _retrieve_results(
        retriever,
        "repository ingestion safety",
        top_k=5,
        retrieval_mode="hybrid",
        source_aware=True,
        semantic_weight=2.0,
        lexical_weight=0.5,
        implementation_weight=1.0,
        test_weight=0.6,
        diagnostic_weight=0.4,
    )

    assert actual == expected
    retriever.retrieve_hybrid_text.assert_called_once_with(
        "repository ingestion safety",
        top_k=5,
        source_aware=True,
        semantic_weight=2.0,
        lexical_weight=0.5,
        symbol_weight=0.0,
        source_weights={
            "implementation": 1.0,
            "test": 0.6,
            "diagnostic": 0.4,
        },
    )


def test_weighted_hybrid_rejects_both_fusion_weights_zero():
    with pytest.raises(
    ValueError,
    match="At least one retrieval weight",
    ):
        _retrieve_results(
            Mock(),
            "query",
            top_k=5,
            retrieval_mode="hybrid",
            semantic_weight=0,
            lexical_weight=0,
        )
