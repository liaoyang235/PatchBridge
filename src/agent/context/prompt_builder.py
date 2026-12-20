"""Prompt builder: system prompt + skill index + tool schemas (profile-trimmed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ..tools.registry import Tool

PROMPT_DIR = Path(__file__).resolve().parent / "runtime_prompts"


def load_runtime_prompt(profile: str = "full") -> str:
    common = (PROMPT_DIR / "common.md").read_text(encoding="utf-8")
    extra = ""
    p = PROMPT_DIR / f"{profile}.md"
    if p.exists():
        extra = "\n\n" + p.read_text(encoding="utf-8")
    return common + extra


def build_system_prompt(tools: List[Tool], profile: str = "full",
                        task_instruction: str = "") -> str:
    base = load_runtime_prompt(profile)
    tool_docs = []
    for t in tools:
        tool_docs.append(f"- {t.name} ({t.side_effect}): {t.description}")
    task = f"\n\nTask instruction: {task_instruction}\n" if task_instruction else "\n"
    return (
        base
        + task
        + "\nAvailable tools in this profile:\n"
        + "\n".join(tool_docs)
        + "\n\nUse the tool declarations supplied with the request; arguments must match their schemas."
    )
