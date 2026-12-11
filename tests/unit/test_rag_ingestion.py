
from pathlib import Path

from intelligence.rag.ingestion import ingest_repository
from intelligence.rag.models import DocumentLanguage


def test_ingestion_reads_supported_source_files(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log('hello');\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Project\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("Ignore this file.\n", encoding="utf-8")

    documents = ingest_repository(tmp_path)

    assert len(documents) == 3
    assert {doc.metadata.file_path for doc in documents} == {
        "README.md",
        "app.js",
        "main.py",
    }


def test_ingestion_assigns_correct_language(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("pass\n", encoding="utf-8")

    documents = ingest_repository(tmp_path)

    assert documents[0].metadata.language == DocumentLanguage.PYTHON


def test_ingestion_generates_deterministic_document_ids(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")

    first = ingest_repository(tmp_path)
    second = ingest_repository(tmp_path)

    assert first[0].document_id == second[0].document_id


def test_ingestion_changes_id_when_content_changes(tmp_path: Path) -> None:
    source = tmp_path / "main.py"
    source.write_text("print('first')\n", encoding="utf-8")
    first_id = ingest_repository(tmp_path)[0].document_id

    source.write_text("print('second')\n", encoding="utf-8")
    second_id = ingest_repository(tmp_path)[0].document_id

    assert first_id != second_id


def test_ingestion_ignores_generated_directories(tmp_path: Path) -> None:
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    (source_dir / "main.py").write_text("pass\n", encoding="utf-8")

    generated_dir = tmp_path / ".venv"
    generated_dir.mkdir()
    (generated_dir / "ignored.py").write_text("pass\n", encoding="utf-8")

    documents = ingest_repository(tmp_path)

    assert len(documents) == 1
    assert documents[0].metadata.file_path == "src/main.py"


def test_ingestion_skips_binary_files(tmp_path: Path) -> None:
    (tmp_path / "binary.py").write_bytes(b"print('hello')\x00binary")

    documents = ingest_repository(tmp_path)

    assert documents == []


def test_ingestion_skips_files_exceeding_size_limit(tmp_path: Path) -> None:
    (tmp_path / "large.py").write_text("x" * 100, encoding="utf-8")

    documents = ingest_repository(tmp_path, max_file_bytes=50)

    assert documents == []


def test_ingestion_rejects_invalid_size_limit(tmp_path: Path) -> None:
    try:
        ingest_repository(tmp_path, max_file_bytes=0)
    except ValueError as error:
        assert str(error) == "max_file_bytes must be greater than zero."
    else:
        raise AssertionError("Expected ValueError for zero size limit.")


def test_ingestion_returns_empty_list_for_empty_repository(
    tmp_path: Path,
) -> None:
    assert ingest_repository(tmp_path) == []
