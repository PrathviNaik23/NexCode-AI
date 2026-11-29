from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping


EXTENSION_TO_LANGUAGE = {
    ".py": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".mts": "TypeScript",
    ".cts": "TypeScript",
    ".java": "Java",
    ".c": "C",
    ".h": "C/C++",
    ".hh": "C++",
    ".hpp": "C++",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".cs": "C#",
    ".go": "Go",
    ".rs": "Rust",
    ".php": "PHP",
    ".rb": "Ruby",
    ".swift": "Swift",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".scala": "Scala",
    ".sh": "Shell",
    ".bash": "Shell",
    ".zsh": "Shell",
    ".html": "HTML",
    ".htm": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".sass": "SCSS",
    ".less": "Less",
    ".sql": "SQL",
    ".vue": "Vue",
    ".svelte": "Svelte",
    ".xml": "XML",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".json": "JSON",
    ".md": "Markdown",
}


def detect_languages(
    files: Iterable[Mapping[str, object] | str | Path] | None,
) -> dict[str, int]:
    """Count recognized source/configuration languages by file.

    Accepts scanner metadata mappings (using ``name``, ``path`` or
    ``extension``) as well as paths. Invalid or unrecognized entries are
    ignored so incomplete scan metadata does not abort repository analysis.
    """
    counts: Counter[str] = Counter()
    if files is None or isinstance(files, (str, bytes, Path, Mapping)):
        return {}

    try:
        entries = iter(files)
    except TypeError:
        return {}

    for file in entries:
        if isinstance(file, Mapping):
            raw_extension = file.get("extension")
            if isinstance(raw_extension, str) and raw_extension.strip():
                extension = raw_extension.strip().lower()
                if not extension.startswith("."):
                    extension = f".{extension}"
            else:
                raw_path = file.get("name") or file.get("path")
                if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
                    continue
                extension = Path(raw_path).suffix.lower()
        elif isinstance(file, (str, Path)):
            extension = Path(file).suffix.lower()
        else:
            continue

        language = EXTENSION_TO_LANGUAGE.get(extension)
        if language:
            counts[language] += 1

    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
