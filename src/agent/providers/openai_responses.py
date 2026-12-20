"""OpenAI Responses-API tool-calling provider (wire_api = "responses").

Works with the OpenRouter ICU relay (base_url https://tokenadvent.com/v1,
model gpt-5.6-terra). Reads OPENAI_API_KEY from env if not passed.

Responses API flow:
  POST /responses with flat function tools; response.output contains
  function_call items; append output items to input, then append
  {"type":"function_call_output","call_id":...,"output":...} and call again.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import requests

from ..contracts import ToolCall, ToolResult
from .base import AgentProvider, ProviderDecision


class OpenAIResponsesProvider(AgentProvider):
    is_llm = True

    def __init__(
        self,
        model: str = "gpt-6.3-astra",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        reasoning_effort: str = "low",
        timeout: float = 120.0,
        max_retries: int = 2,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://tokenadvent.com/v1").rstrip("/")
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.max_retries = max_retries
        self.instructions = ""
        self.input_items: List[Dict[str, Any]] = []
        self.tool_specs: List[Dict[str, Any]] = []
        self.budget = None
        self.total_tokens = 0
        self.call_count = 0

    def reset(self, instruction: str, tools: List[Any], system_prompt: str, budget=None) -> None:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.budget = budget
        self.instructions = system_prompt
        self.input_items = [{"role": "user", "content": instruction}]
        self.tool_specs = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.args_schema,
            }
            for t in tools
        ]
        self.total_tokens = 0
        self.call_count = 0

    def record_result(self, call: ToolCall, result: ToolResult) -> None:
        self.input_items.append({
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": result.to_llm_text(),
        })
        if result.images:
            import base64
            content = [{
                "type": "input_text",
                "text": f"Tool '{call.name}' returned image observation(s). Inspect them carefully.",
            }]
            for img_path in result.images:
                with open(img_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                content.append({
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{b64}",
                })
            self.input_items.append({"role": "user", "content": content})

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}/responses"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                return resp.json()
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Responses API request failed: {last_err}")

    def decide(self, state: Dict[str, Any], last_result: Optional[ToolResult], step: int) -> ProviderDecision:
        if self.budget is not None:
            if not self.budget.check("max_llm_calls", 1):
                return ProviderDecision("finish", {"status": "failed", "summary": "LLM call budget exhausted"})
            self.budget.consume("max_llm_calls", 1)
        self.input_items.append({
            "role": "user",
            "content": "STATE_SUMMARY: " + json.dumps(state, default=str),
        })
        payload = {
            "model": self.model,
            "instructions": self.instructions,
            "input": self.input_items,
            "tools": self.tool_specs,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "reasoning": {"effort": self.reasoning_effort},
        }
        data = self._post(payload)
        self.call_count += 1
        usage = data.get("usage") or {}
        tok = int(usage.get("total_tokens", 0) or 0)
        self.total_tokens += tok
        if self.budget is not None and tok:
            self.budget.consume("max_tokens", tok)
        output = data.get("output") or []
        # persist full output items for the next turn
        for item in output:
            self.input_items.append(item)
        text_parts = []
        fn_calls = []
        for item in output:
            itype = item.get("type")
            if itype == "function_call":
                fn_calls.append(item)
            elif itype == "message":
                for c in item.get("content") or []:
                    if c.get("type") in ("output_text", "text"):
                        text_parts.append(c.get("text", ""))
        thought = "\n".join(text_parts).strip()
        if not fn_calls:
            return ProviderDecision(
                "finish",
                {"status": "done", "summary": thought[:2000] or "no tool call returned"},
                thought=thought,
            )
        fc = fn_calls[0]
        name = fc.get("name", "")
        raw_args = fc.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(args, dict):
                args = {}
        except Exception:
            args = {}
        call_id = fc.get("call_id") or fc.get("id") or f"resp_call_{step}"
        return ProviderDecision(name, args, thought=thought, call_id=call_id)
