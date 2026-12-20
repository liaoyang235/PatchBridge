"""Helpers for normalizing structured policy edit specs across tools.

Accepts canonical agent format:
  {"ops":[{"op":"output_row_gain","action_index":7,"gain":1.1}], "hypothesis": "..."}
and compiler/archive record format (top-level edits or entries inside ops):
  {"edits":[{"kind":"group_grip_bias","params":{"action_index":7,"bias_delta":-0.1}}]}
  {"ops":[{"kind":"group_grip_bias","params":{"action_index":7,"bias_delta":-0.1}}]}
by converting convertible records into canonical ops.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List


def _convert_record(e: Any, i: int) -> Dict[str, Any]:
    if not isinstance(e, dict):
        raise ValueError(f"edit record {i} must be an object")
    if "op" in e:
        return e
    kind = str(e.get("kind", ""))
    params = e.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError(f"edit record {i} params must be an object")
    if "action_index" in params and "gain" in params:
        return {"op": "output_row_gain",
                "action_index": int(params["action_index"]),
                "gain": float(params["gain"])}
    if "action_index" in params and "bias_delta" in params:
        return {"op": "output_bias_shift",
                "action_index": int(params["action_index"]),
                "bias_delta": float(params["bias_delta"])}
    raise ValueError(
        f"cannot convert edit record kind='{kind}' params={sorted(params)} to an edit op; "
        "use {\"ops\":[{\"op\":\"output_row_gain\",\"action_index\":7,\"gain\":1.1}]} "
        "or {\"op\":\"output_bias_shift\",\"action_index\":7,\"bias_delta\":-0.1}"
    )


def decode_edit_spec(edit_spec: Any) -> Dict[str, Any]:
    spec = edit_spec
    if isinstance(spec, str):
        for _ in range(2):
            if not isinstance(spec, str):
                break
            try:
                spec = json.loads(spec)
            except Exception:
                break
    if not isinstance(spec, dict):
        raise ValueError("edit_spec must be an object")
    if isinstance(spec.get("ops"), str):
        try:
            spec = {**spec, "ops": json.loads(spec["ops"])}
        except Exception as e:
            raise ValueError(f"could not decode edit_spec.ops: {e}")
    if "ops" not in spec and isinstance(spec.get("edits"), list):
        ops = [_convert_record(e, i) for i, e in enumerate(spec["edits"])]
        spec = {**spec, "ops": ops}
    if isinstance(spec.get("ops"), list):
        ops = []
        for i, e in enumerate(spec["ops"]):
            if isinstance(e, dict) and "op" not in e and "kind" in e:
                ops.append(_convert_record(e, i))
            else:
                ops.append(e)
        spec = {**spec, "ops": ops}
    return spec
