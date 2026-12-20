"""OpenAI-compatible chat-completions tool-calling provider.

Configure with env vars:
  OPENAI_API_KEY   (required)
  OPENAI_BASE_URL  (default https://api.openai.com/v1)
or pass api_key/base_url/model to the constructor.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import requests

from ..contracts import ToolCall, ToolResult
from .base import AgentProvider, ProviderDecision


class OpenAICompatProvider(AgentProvider):
    is_llm = True

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 180.0,
        max_retries: int = 2,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.messages: List[Dict[str, Any]] = []
        self.tool_specs: List[Dict[str, Any]] = []
        self.budget = None
        self.pending_call_id: Optional[str] = None
        self.total_tokens = 0

    def reset(self, instruction: str, tools: List[Any], system_prompt: str, budget=None) -> None:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; use RuleAgentProvider for offline runs")
        self.budget = budget
        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
        ]
        self.tool_specs = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.args_schema,
                },
            }
            for t in tools
        ]
        self.pending_call_id = None

    def record_result(self, call: ToolCall, result: ToolResult) -> None:
        self.messages.append({
            "role": "tool",
            "tool_call_id": call.call_id,
            "content": result.to_llm_text(),
        })
        if result.images:
            import base64
            content = [{
                "type": "text",
                "text": (f"Tool '{call.name}' returned image observation(s). "
                         f"Inspect the image pixels carefully and use the declared tools to localize/verify."),
            }]
            for img_path in result.images:
                with open(img_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })
            self.messages.append({"role": "user", "content": content})
        self.pending_call_id = None

    def _strip_images_from_history(self) -> None:
        """Keep each rendered image only for the single LLM turn that consumes it.

        Re-sending a base64 image in every later request burns tens of thousands of
        prompt tokens per step. After the model has produced its decision for the
        image-bearing turn, replace the data URI with a compact text marker; the
        agent can call perceive_scene again if it needs to re-inspect the scene.
        """
        for msg in self.messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            has_image = any(isinstance(part, dict) and part.get("type") == "image_url" for part in content)
            if not has_image:
                continue
            texts = [part.get("text", "") for part in content
                     if isinstance(part, dict) and part.get("type") == "text"]
            texts.append("[image observation was shown on this turn; call perceive_scene again to re-inspect]")
            msg["content"] = "\n".join(t for t in texts if t)

    def _chat(self) -> Dict[str, Any]:
        import time
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": self.messages,
            "tools": self.tool_specs,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Chat completions request failed: {last_err}")

    def decide(self, state: Dict[str, Any], last_result: Optional[ToolResult], step: int) -> ProviderDecision:
        if self.budget is not None:
            if not self.budget.check("max_llm_calls", 1):
                return ProviderDecision("finish", {"status": "failed", "summary": "LLM call budget exhausted"})
            self.budget.consume("max_llm_calls", 1)
        # inject compact state summary as a user message once per step; replace the
        # previous summary instead of accumulating every historical snapshot
        self.messages = [
            m for m in self.messages
            if not (m.get("role") == "user" and isinstance(m.get("content"), str)
                    and m["content"].startswith("STATE_SUMMARY: "))
        ]
        self.messages.append({
            "role": "user",
            "content": "STATE_SUMMARY: " + json.dumps(state, default=str),
        })
        had_image = any(
            isinstance(m.get("content"), list)
            and any(isinstance(part, dict) and part.get("type") == "image_url" for part in m["content"])
            for m in self.messages
        )
        data = self._chat()
        if had_image:
            self._strip_images_from_history()
        usage = data.get("usage") or {}
        tok = int(usage.get("total_tokens", 0) or 0)
        self.total_tokens += tok
        if self.budget is not None and tok:
            self.budget.consume("max_tokens", tok)
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return ProviderDecision("finish", {"status": "done", "summary": content[:2000]}, thought=content)
        tc = tool_calls[0]
        fn = tc.get("function", {})
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(args, dict):
                args = {}
        except Exception:
            args = {}
        call_id = tc.get("id") or f"llm_call_{step}"
        # record assistant message with the tool call so the tool message can follow
        self.messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": [tc],
        })
        # store call_id for record_result matching; ToolCall id set later by runtime
        self.pending_call_id = call_id
        return ProviderDecision(name, args, thought=content, call_id=call_id)
