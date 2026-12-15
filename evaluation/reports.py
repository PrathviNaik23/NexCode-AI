
"""Persistent JSON and CSV reports for NexCode AI evaluation."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evaluation.benchmark import BenchmarkReport


REPORT_LIMITATIONS = (
    "Metrics reflect only the manually defined ground-truth dataset.",
    "Unjudged retrieved chunks are not automatically considered irrelevant.",
    "Results do not establish general retrieval accuracy across all repositories.",
)


def _validate_report(report: object) -> None:
    """Validate report structure without relying on module identity."""

    required_attributes = (
        "total_queries",
        "precision_at_k",
        "recall_at_k",
        "mean_reciprocal_rank",
        "evaluations",
    )

    if (
        not is_dataclass(report)
        or isinstance(report, type)
        or not all(
            hasattr(report, attribute)
            for attribute in required_attributes
        )
    ):
        raise TypeError(
            "report must be a compatible BenchmarkReport dataclass."
        )


def _validate_retrieval_mode(retrieval_mode: str) -> None:
    """Validate the supported retrieval strategy."""

    if (
        not isinstance(retrieval_mode, str)
        or retrieval_mode not in ("semantic", "hybrid")
    ):
        raise ValueError(
            "retrieval_mode must be either 'semantic' or 'hybrid'."
        )


def write_benchmark_reports(
    report: BenchmarkReport,
    output_dir: str | Path,
    *,
    model_name: str,
    repository: str | Path,
    top_k: int,
    retrieval_mode: str = "semantic",
    source_aware: bool = False,
    semantic_weight: float = 1.0,
    lexical_weight: float = 1.0,
    symbol_weight: float = 0.0,
    implementation_weight: float = 1.0,
    test_weight: float = 0.90,
    diagnostic_weight: float = 0.80,
) -> tuple[Path, Path]:
    """Write a benchmark report in JSON and CSV formats.

    Source-aware and symbol-aware hybrid reports use distinct filenames
    so they never overwrite standard hybrid baseline reports.
    """

    _validate_report(report)

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    _validate_retrieval_mode(retrieval_mode)

    if not isinstance(source_aware, bool):
        raise ValueError("source_aware must be a boolean.")

    if source_aware and retrieval_mode != "hybrid":
        raise ValueError(
            "source_aware reports require hybrid retrieval mode."
        )

    weights = {
        "semantic_weight": semantic_weight,
        "lexical_weight": lexical_weight,
        "symbol_weight": symbol_weight,
        "implementation_weight": implementation_weight,
        "test_weight": test_weight,
        "diagnostic_weight": diagnostic_weight,
    }

    for name, value in weights.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be a finite non-negative number."
            )

    if (
        semantic_weight == 0
        and lexical_weight == 0
        and symbol_weight == 0
    ):
        raise ValueError(
            "At least one retrieval weight must be greater than zero."
        )

    if symbol_weight > 0 and retrieval_mode != "hybrid":
        raise ValueError(
            "symbol_weight requires hybrid retrieval mode."
        )

    output_path = Path(output_dir).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).isoformat()
    repository_path = Path(repository).expanduser().resolve()

    metadata = {
        "generated_at_utc": timestamp,
        "model_name": model_name,
        "repository": str(repository_path),
        "top_k": top_k,
        "retrieval_mode": retrieval_mode,
        "source_aware": source_aware,
        **weights,
        "total_queries": report.total_queries,
    }

    report_data = {
        "metadata": metadata,
        "summary": {
            "precision_at_k": report.precision_at_k,
            "recall_at_k": report.recall_at_k,
            "mean_reciprocal_rank": report.mean_reciprocal_rank,
        },
        "evaluations": [
            asdict(evaluation)
            for evaluation in report.evaluations
        ],
        "limitations": list(REPORT_LIMITATIONS),
    }

    if retrieval_mode == "semantic":
        suffix = ""
    else:
        suffix_parts = ["hybrid"]

        if source_aware:
            suffix_parts.append("source_aware")

        if symbol_weight > 0:
            suffix_parts.append("symbol_aware")

        suffix = "_" + "_".join(suffix_parts)

    json_path = output_path / f"benchmark_report{suffix}.json"
    csv_path = output_path / f"benchmark_report{suffix}.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            report_data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")

    csv_fields = [
        "query_id",
        "query",
        "precision",
        "recall",
        "reciprocal_rank",
        "relevant_chunk_ids",
        "retrieved_chunk_ids",
        "model_name",
        "repository",
        "top_k",
        "retrieval_mode",
        "source_aware",
        "semantic_weight",
        "lexical_weight",
        "symbol_weight",
        "implementation_weight",
        "test_weight",
        "diagnostic_weight",
        "generated_at_utc",
    ]

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields,
        )

        writer.writeheader()

        for evaluation in report.evaluations:
            writer.writerow({
                "query_id": evaluation.query_id,
                "query": evaluation.query,
                "precision": evaluation.precision,
                "recall": evaluation.recall,
                "reciprocal_rank": evaluation.reciprocal_rank,
                "relevant_chunk_ids": json.dumps(
                    evaluation.relevant_chunk_ids
                ),
                "retrieved_chunk_ids": json.dumps(
                    evaluation.retrieved_chunk_ids
                ),
                "model_name": model_name,
                "repository": str(repository_path),
                "top_k": top_k,
                "retrieval_mode": retrieval_mode,
                "source_aware": source_aware,
                **weights,
                "generated_at_utc": timestamp,
            })

    return json_path, csv_path
