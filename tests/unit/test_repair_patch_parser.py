import json

import pytest

from intelligence.repair_engine import PatchParseError, PatchSchemaError, parse_generated_patch
from repair_helpers import make_context, make_patch


def test_parser_accepts_structured_json_only(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    patch = make_patch(request)
    assert parse_generated_patch(patch.model_dump(mode="json")) == patch
    assert parse_generated_patch(patch.model_dump_json()) == patch


@pytest.mark.parametrize("output", ["", "Here is your patch", "--- a/app/service.py\n+++ b/app/service.py"])
def test_parser_rejects_missing_or_free_form_patch_prose(output):
    with pytest.raises(PatchParseError):
        parse_generated_patch(output)


def test_parser_rejects_extra_fields_missing_fields_and_invalid_enums(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    payload = make_patch(request).model_dump(mode="json")
    payload["unexpected"] = "field"
    with pytest.raises(PatchSchemaError):
        parse_generated_patch(json.dumps(payload))
    payload = make_patch(request).model_dump(mode="json")
    payload["files"][0]["operation"] = "run_command"
    with pytest.raises(PatchSchemaError):
        parse_generated_patch(payload)
