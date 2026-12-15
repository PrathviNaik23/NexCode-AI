import csv
import json

import pytest

from evaluation.benchmark import (
    BenchmarkReport,
    QueryEvaluation,
)
from evaluation.reports import write_benchmark_reports


@pytest.fixture
def sample_report():
    evaluation = QueryEvaluation(
        query_id="Q01",
        query="Where is repository analysis performed?",
        precision=0.2,
        recall=1.0,
        reciprocal_rank=1.0,
        relevant_chunk_ids=("chunk-1",),
        retrieved_chunk_ids=(
            "chunk-1",
            "chunk-2",
            "chunk-3",
            "chunk-4",
            "chunk-5",
        ),
    )

    return BenchmarkReport(
        total_queries=1,
        precision_at_k=0.2,
        recall_at_k=1.0,
        mean_reciprocal_rank=1.0,
        evaluations=(evaluation,),
    )


def test_generates_json_and_csv_reports(
    tmp_path,
    sample_report,
):
    json_path, csv_path = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
    )

    assert json_path.exists()
    assert csv_path.exists()


def test_json_report_contains_correct_metadata(
    tmp_path,
    sample_report,
):
    json_path, _ = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
    )

    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["metadata"]["model_name"] == "test-model"
    assert data["metadata"]["top_k"] == 5
    assert data["metadata"]["total_queries"] == 1
    assert data["metadata"]["retrieval_mode"] == "semantic"
    assert data["summary"]["precision_at_k"] == 0.2
    assert data["summary"]["recall_at_k"] == 1.0
    assert data["summary"]["mean_reciprocal_rank"] == 1.0


def test_json_report_contains_query_evaluation(
    tmp_path,
    sample_report,
):
    json_path, _ = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
    )

    data = json.loads(json_path.read_text(encoding="utf-8"))
    evaluation = data["evaluations"][0]

    assert evaluation["query_id"] == "Q01"
    assert evaluation["precision"] == 0.2
    assert evaluation["recall"] == 1.0
    assert evaluation["reciprocal_rank"] == 1.0
    assert evaluation["relevant_chunk_ids"] == ["chunk-1"]


def test_json_report_contains_limitations(
    tmp_path,
    sample_report,
):
    json_path, _ = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
    )

    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert len(data["limitations"]) >= 1
    assert any(
        "ground-truth" in item
        for item in data["limitations"]
    )


def test_csv_report_contains_query_metrics(
    tmp_path,
    sample_report,
):
    _, csv_path = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
    )

    with csv_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["query_id"] == "Q01"
    assert float(rows[0]["precision"]) == 0.2
    assert float(rows[0]["recall"]) == 1.0
    assert rows[0]["model_name"] == "test-model"
    assert rows[0]["retrieval_mode"] == "semantic"


def test_rejects_invalid_model_name(
    tmp_path,
    sample_report,
):
    with pytest.raises(ValueError, match="model_name"):
        write_benchmark_reports(
            sample_report,
            tmp_path,
            model_name=" ",
            repository=tmp_path,
            top_k=5,
        )


def test_rejects_invalid_top_k(
    tmp_path,
    sample_report,
):
    with pytest.raises(ValueError, match="top_k"):
        write_benchmark_reports(
            sample_report,
            tmp_path,
            model_name="test-model",
            repository=tmp_path,
            top_k=True,
        )


def test_rejects_invalid_report_type(tmp_path):
    with pytest.raises(TypeError, match="BenchmarkReport"):
        write_benchmark_reports(
            {},
            tmp_path,
            model_name="test-model",
            repository=tmp_path,
            top_k=5,
        )


def test_hybrid_report_uses_separate_files(
    tmp_path,
    sample_report,
):
    json_path, csv_path = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
        retrieval_mode="hybrid",
    )

    assert json_path.name == "benchmark_report_hybrid.json"
    assert csv_path.name == "benchmark_report_hybrid.csv"


def test_report_contains_hybrid_retrieval_mode(
    tmp_path,
    sample_report,
):
    json_path, csv_path = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
        retrieval_mode="hybrid",
    )

    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["metadata"]["retrieval_mode"] == "hybrid"

    with csv_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    assert rows[0]["retrieval_mode"] == "hybrid"


def test_report_rejects_invalid_retrieval_mode(
    tmp_path,
    sample_report,
):
    with pytest.raises(ValueError, match="retrieval_mode"):
        write_benchmark_reports(
            sample_report,
            tmp_path,
            model_name="test-model",
            repository=tmp_path,
            top_k=5,
            retrieval_mode="invalid",
        )


def test_semantic_and_hybrid_reports_do_not_overwrite_each_other(
    tmp_path,
    sample_report,
):
    semantic_json, semantic_csv = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
        retrieval_mode="semantic",
    )

    hybrid_json, hybrid_csv = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
        retrieval_mode="hybrid",
    )

    assert semantic_json.exists()
    assert semantic_csv.exists()
    assert hybrid_json.exists()
    assert hybrid_csv.exists()
    assert semantic_json != hybrid_json
    assert semantic_csv != hybrid_csv

def test_symbol_aware_report_records_weight_and_uses_unique_filename(
    tmp_path,
    sample_report,
):
    json_path, csv_path = write_benchmark_reports(
        sample_report,
        tmp_path,
        model_name="test-model",
        repository=tmp_path,
        top_k=5,
        retrieval_mode="hybrid",
        symbol_weight=1.0,
    )

    assert json_path.name == "benchmark_report_hybrid_symbol_aware.json"
    assert csv_path.name == "benchmark_report_hybrid_symbol_aware.csv"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["metadata"]["symbol_weight"] == 1.0

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert float(rows[0]["symbol_weight"]) == 1.0


def test_report_rejects_symbol_weight_in_semantic_mode(
    tmp_path,
    sample_report,
):
    with pytest.raises(ValueError, match="symbol_weight requires hybrid"):
        write_benchmark_reports(
            sample_report,
            tmp_path,
            model_name="test-model",
            repository=tmp_path,
            top_k=5,
            retrieval_mode="semantic",
            symbol_weight=1.0,
        )


def test_report_rejects_all_zero_retrieval_weights(
    tmp_path,
    sample_report,
):
    with pytest.raises(ValueError, match="At least one retrieval weight"):
        write_benchmark_reports(
            sample_report,
            tmp_path,
            model_name="test-model",
            repository=tmp_path,
            top_k=5,
            retrieval_mode="hybrid",
            semantic_weight=0.0,
            lexical_weight=0.0,
            symbol_weight=0.0,
        )