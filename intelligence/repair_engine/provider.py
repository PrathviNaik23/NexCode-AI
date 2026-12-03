"""Vendor-neutral patch provider contract and deterministic offline provider."""
from __future__ import annotations

from typing import Protocol

from .models import GeneratedPatch, RepairRequest
from .prompt import RepairPrompt


class RepairProvider(Protocol):
    """Providers receive only an allowlisted, bounded request and prompt."""

    def generate_patch(self, request: RepairRequest, prompt: RepairPrompt) -> GeneratedPatch | str | dict:
        """Return a structured candidate patch; never apply or execute it."""


class FakeRepairProvider:
    """Deterministic provider for unit tests and offline use."""

    def __init__(self, response: GeneratedPatch | str | dict) -> None:
        self._response = response
        self.calls = 0
        self.last_request: RepairRequest | None = None
        self.last_prompt: RepairPrompt | None = None

    def generate_patch(self, request: RepairRequest, prompt: RepairPrompt) -> GeneratedPatch | str | dict:
        self.calls += 1
        self.last_request = request
        self.last_prompt = prompt
        return self._response
