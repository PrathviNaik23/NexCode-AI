"""Deterministic, token-budgeted assembly of retrieved repository context."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

from intelligence.rag.models import RetrievalResult


TokenCounter = Callable[[str], int]


@dataclass(frozen=True, slots=True)
class ContextExclusion:
    """A retrieved chunk excluded from the assembled context."""

    result: RetrievalResult
    reason: str


@dataclass(frozen=True, slots=True)
class ContextBuildResult:
    """Structured output from repository context assembly."""

    content: str
    included_chunks: tuple[RetrievalResult, ...]
    excluded_chunks: tuple[ContextExclusion, ...]
    token_count: int
    token_budget: int
    token_count_is_estimate: bool


class ContextBuilder:
    """Build deterministic repository context within a token budget.

    Results are considered in their input order, which should be retrieval
    relevance order. Chunks are never cut mid-content: a chunk that does not
    fit is excluded, and later smaller chunks are still considered.
    """

    def __init__(
        self,
        token_budget: int = 4000,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if isinstance(token_budget, bool) or not isinstance(token_budget, int):
            raise ValueError("token_budget must be an integer.")

        if token_budget <= 0:
            raise ValueError("token_budget must be greater than zero.")

        self.token_budget = token_budget
        self._token_counter = (
            token_counter
            if token_counter is not None
            else self._estimate_tokens
        )
        self._uses_estimator = token_counter is None

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Roughly estimate tokens at approximately four characters each."""
        if not text:
            return 0

        return (len(text) + 3) // 4

    def _count_tokens(self, text: str) -> int:
        count = self._token_counter(text)

        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                "token_counter must return a non-negative integer."
            )

        return count

    @staticmethod
    def _render_chunk(result: RetrievalResult) -> str:
        chunk = result.chunk

        header = (
            f"Source: {chunk.file_path}\n"
            f"Language: {chunk.language.value}\n"
            f"Lines: {chunk.start_line}-{chunk.end_line}"
        )

        if chunk.symbol_name:
            header += f"\nSymbol: {chunk.symbol_name}"

        # Use a fence longer than any backtick sequence in the source.
        backtick_runs = re.findall(r"`+", chunk.content)
        longest_run = max(
            (len(run) for run in backtick_runs),
            default=0,
        )
        fence = "`" * max(3, longest_run + 1)

        return (
            f"{header}\n"
            f"{fence}{chunk.language.value}\n"
            f"{chunk.content}\n"
            f"{fence}"
        )

    def build(
        self,
        results: Sequence[RetrievalResult],
    ) -> ContextBuildResult:
        """Assemble retrieved chunks without exceeding the configured budget."""
        included: list[RetrievalResult] = []
        excluded: list[ContextExclusion] = []
        seen_chunk_ids: set[str] = set()

        for result in results:
            chunk_id = result.chunk.chunk_id

            if chunk_id in seen_chunk_ids:
                excluded.append(
                    ContextExclusion(
                        result=result,
                        reason="duplicate_chunk",
                    )
                )
                continue

            seen_chunk_ids.add(chunk_id)

            candidate_chunks = [*included, result]
            candidate_content = "\n\n".join(
                self._render_chunk(item)
                for item in candidate_chunks
            )
            candidate_count = self._count_tokens(candidate_content)

            if candidate_count > self.token_budget:
                excluded.append(
                    ContextExclusion(
                        result=result,
                        reason="token_budget_exceeded",
                    )
                )
                continue

            included.append(result)

        content = "\n\n".join(
            self._render_chunk(result)
            for result in included
        )
        token_count = self._count_tokens(content) if content else 0

        return ContextBuildResult(
            content=content,
            included_chunks=tuple(included),
            excluded_chunks=tuple(excluded),
            token_count=token_count,
            token_budget=self.token_budget,
            token_count_is_estimate=self._uses_estimator,
        )
