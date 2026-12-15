import pytest

from intelligence.rag.context_builder import ContextBuilder
from intelligence.rag.models import (
    ChunkType,
    CodeChunk,
    DocumentLanguage,
    RetrievalResult,
)


def make_result(
    chunk_id: str,
    *,
    content: str = "def calculate():\n    return 42",
    file_path: str = "src/main.py",
    symbol_name: str | None = "calculate",
    rank: int = 1,
) -> RetrievalResult:
    chunk = CodeChunk(
        chunk_id=chunk_id,
        document_id=f"document-{chunk_id}",
        file_path=file_path,
        language=DocumentLanguage.PYTHON,
        chunk_type=ChunkType.FUNCTION,
        symbol_name=symbol_name,
        content=content,
        start_line=10,
        end_line=11,
    )

    return RetrievalResult(
        chunk=chunk,
        score=0.95,
        rank=rank,
    )


def test_context_builder_handles_empty_results() -> None:
    result = ContextBuilder().build([])

    assert result.content == ""
    assert result.included_chunks == ()
    assert result.excluded_chunks == ()
    assert result.token_count == 0


def test_context_builder_preserves_source_metadata() -> None:
    retrieved = make_result(
        "chunk-1",
        file_path="src/services/payment.py",
        symbol_name="process_payment",
    )

    result = ContextBuilder().build([retrieved])

    assert "src/services/payment.py" in result.content
    assert "process_payment" in result.content
    assert "Lines: 10-11" in result.content
    assert "def calculate():" in result.content
    assert result.included_chunks == (retrieved,)


def test_context_builder_removes_duplicate_chunk_ids() -> None:
    first = make_result("chunk-1", rank=1)
    duplicate = make_result("chunk-1", rank=2)

    result = ContextBuilder().build([first, duplicate])

    assert result.included_chunks == (first,)
    assert len(result.excluded_chunks) == 1
    assert result.excluded_chunks[0].reason == "duplicate_chunk"


def test_context_builder_never_exceeds_token_budget() -> None:
    retrieved = [
        make_result("chunk-1"),
        make_result("chunk-2"),
    ]

    # Determine the exact count for the first chunk using the same renderer.
    first_only = ContextBuilder(
        token_budget=100_000,
        token_counter=len,
    ).build([retrieved[0]])

    result = ContextBuilder(
        token_budget=first_only.token_count,
        token_counter=len,
    ).build(retrieved)

    assert result.token_count <= result.token_budget
    assert result.included_chunks == (retrieved[0],)
    assert result.excluded_chunks[0].reason == "token_budget_exceeded"


def test_context_builder_skips_oversized_chunk_and_checks_later_chunks() -> None:
    oversized = make_result(
        "large",
        content="x" * 1000,
    )
    smaller = make_result(
        "small",
        content="return 1",
        symbol_name="small_function",
    )

    small_only = ContextBuilder(
        token_budget=100_000,
        token_counter=len,
    ).build([smaller])

    result = ContextBuilder(
        token_budget=small_only.token_count,
        token_counter=len,
    ).build([oversized, smaller])

    assert result.included_chunks == (smaller,)
    assert len(result.excluded_chunks) == 1
    assert result.excluded_chunks[0].result == oversized
    assert result.excluded_chunks[0].reason == "token_budget_exceeded"


def test_context_builder_preserves_input_ranking_order() -> None:
    first = make_result(
        "rank-1", symbol_name="first_function", rank=1
    )
    second = make_result(
        "rank-2", symbol_name="second_function", rank=2
    )

    result = ContextBuilder().build([first, second])

    assert result.included_chunks == (first, second)
    assert result.content.index("first_function") < (
        result.content.index("second_function")
    )


def test_default_token_counter_is_marked_as_estimate() -> None:
    result = ContextBuilder().build([make_result("chunk-1")])

    assert result.token_count > 0
    assert result.token_count_is_estimate is True


def test_custom_token_counter_is_not_marked_as_estimate() -> None:
    result = ContextBuilder(
        token_budget=1000,
        token_counter=len,
    ).build([make_result("chunk-1")])

    assert result.token_count > 0
    assert result.token_count_is_estimate is False


@pytest.mark.parametrize("token_budget", [0, -1, True, 1.5])
def test_context_builder_rejects_invalid_token_budget(
    token_budget: int,
) -> None:
    with pytest.raises(ValueError):
        ContextBuilder(token_budget=token_budget)


@pytest.mark.parametrize("invalid_count", [-1, True, 1.5, "10"])
def test_context_builder_rejects_invalid_token_counter_result(
    invalid_count: object,
) -> None:
    builder = ContextBuilder(
        token_budget=1000,
        token_counter=lambda _: invalid_count,
    )

    with pytest.raises(ValueError):
        builder.build([make_result("chunk-1")])
