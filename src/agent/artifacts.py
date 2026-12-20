"""Artifact store: observations, probe traces, edit logs, trajectories on disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._counter = 0

    def _next_name(self, prefix: str, ext: str) -> Path:
        self._counter += 1
        return self.root / f"{self._counter:04d}_{prefix}.{ext}"

    def save_json(self, prefix: str, obj: Any) -> str:
        p = self._next_name(prefix, "json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)
        return str(p)

    def save_text(self, prefix: str, text: str) -> str:
        p = self._next_name(prefix, "txt")
        p.write_text(text, encoding="utf-8")
        return str(p)

    def save_npz(self, prefix: str, arrays: Dict[str, Any]) -> str:
        p = self._next_name(prefix, "npz")
        np.savez(p, **arrays)
        return str(p)

    def save_image(self, prefix: str, image: np.ndarray) -> str:
        from PIL import Image

        p = self._next_name(prefix, "png")
        Image.fromarray(np.asarray(image, dtype=np.uint8)).save(p)
        return str(p)

    def path(self, rel: str) -> str:
        return str(self.root / rel)
