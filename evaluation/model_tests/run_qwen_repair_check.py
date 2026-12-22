
"""Run a real, read-only Qwen repair-generation check."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Add the project root before importing project modules.
sys.path.insert(0, str(ROOT))

from intelligence.llm import OllamaClient, OllamaConfig, OllamaRepairProvider
from intelligence.repair_engine.generator import generate_repair

# Add the unit-test helpers after the project root is available.
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from repair_helpers import make_context


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="nexcode-repair-") as directory:
        repository_root = Path(directory)

        _, _, _, _, request = make_context(repository_root)

        print("\n=== REPAIR REQUEST ===")
        print("Plan ID:", request.plan.plan_id)
        print("Diagnosis ID:", request.plan.diagnosis_id)
        print("Allowed files:", request.allowed_files)
        print("Intended change:", request.plan.intended_change)

        client = OllamaClient(
            OllamaConfig(
                base_url="http://localhost:11434",
                model="qwen2.5-coder:3b",
                timeout=180.0,
            )
        )
        provider = OllamaRepairProvider(client)

        print("\n=== GENERATING CANDIDATE WITH QWEN ===")
        result = generate_repair(
            request=request,
            provider=provider,
            repository_root=str(repository_root),
        )

        print("\n=== VALIDATION RESULT ===")
        print(result.model_dump_json(indent=2))

        if result.candidate_patch is not None:
            print("\nSUCCESS: Qwen generated a valid repair candidate.")
            print("The candidate was validated but NOT applied.")
        else:
            print("\nNOT VALIDATED: No candidate patch was accepted.")
            print("Inspect the validation details above.")


if __name__ == "__main__":
    main()
