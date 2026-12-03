"""Accept only strict structured JSON patch output, never free-form diff prose."""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from .errors import PatchParseError, PatchSchemaError
from .models import GeneratedPatch

MAX_PATCH_JSON_CHARS = 200000


def parse_generated_patch(raw: str | Mapping[str, Any] | GeneratedPatch) -> GeneratedPatch:
    if isinstance(raw, GeneratedPatch):
        try:
            if len(raw.model_dump_json()) > MAX_PATCH_JSON_CHARS:
                raise PatchParseError("provider patch output exceeds the size limit")
            return GeneratedPatch.model_validate_json(raw.model_dump_json(), strict=True)
        except PatchParseError:
            raise
        except ValidationError as error:
            raise PatchSchemaError("provider output does not match the structured patch schema") from error
    if isinstance(raw, str):
        if not raw.strip():
            raise PatchParseError("provider returned empty patch output")
        if len(raw) > MAX_PATCH_JSON_CHARS:
            raise PatchParseError("provider patch output exceeds the size limit")
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, ValueError) as error:
            raise PatchParseError("provider output must be structured patch JSON") from error
    elif isinstance(raw, Mapping):
        try:
            encoded = json.dumps(raw, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as error:
            raise PatchParseError("provider output is not JSON serializable") from error
        if len(encoded) > MAX_PATCH_JSON_CHARS:
            raise PatchParseError("provider patch output exceeds the size limit")
        payload = raw
    else:
        raise PatchParseError("provider returned missing or unsupported patch output")
    try:
        encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return GeneratedPatch.model_validate_json(encoded, strict=True)
    except ValidationError as error:
        raise PatchSchemaError("provider output does not match the structured patch schema") from error
    except (TypeError, ValueError) as error:
        raise PatchParseError("provider output is not valid structured JSON") from error
