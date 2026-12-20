"""Physics Calibration Cache / Policy Patch Library.

Stores compiled full-weight patches (state_dict) indexed by space_id and
object-group mechanical signature features. Supports lookup by feature distance,
verify-before-reuse, success statistics, and space invalidation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from policy_model import PolicyMLP, load_policy, save_policy

DEFAULT_FEATURE_SCALES = {
    "mass_kg": 0.05,
    "friction_ratio": 0.25,
    "stiffness_N_per_m": 3000.0,
    "slip_ratio": 0.20,
    "grip_force_N": 1.5,
    "push_box_disp": 0.05,
}


def _clean_features(features: Optional[Dict[str, Any]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not features:
        return out
    for k, v in features.items():
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fv):
            out[k] = fv
    return out


class PatchLibrary:
    def __init__(self, root: str | Path = "logs/patch_library"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        if self.index_path.exists():
            with open(self.index_path, "r", encoding="utf-8") as f:
                self.index = json.load(f)
        else:
            self.index = {"next_id": 1, "entries": []}

    # ----- persistence -----
    def _save_index(self) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self.index, f, indent=2)

    # ----- add / store -----
    def add_entry(
        self,
        space_id: str,
        group_id: str,
        base_policy: str,
        patched_policy: PolicyMLP,
        patch_kind: str,
        theta_space: Optional[Dict[str, Any]] = None,
        theta_group: Optional[Dict[str, Any]] = None,
        features: Optional[Dict[str, Any]] = None,
        edits: Optional[List[Dict[str, Any]]] = None,
        feature_scales: Optional[Dict[str, float]] = None,
        success_stats: Optional[Dict[str, int]] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        entry_id = f"e{self.index['next_id']:04d}"
        self.index["next_id"] += 1
        entry_dir = self.root / "entries" / entry_id
        entry_dir.mkdir(parents=True, exist_ok=True)
        patch_rel = f"entries/{entry_id}/policy.pt"
        save_policy(patched_policy, self.root / patch_rel)

        scales = dict(DEFAULT_FEATURE_SCALES)
        if feature_scales:
            scales.update(feature_scales)
        # keep only mechanical-signature features that have a defined scale
        feat_all = _clean_features(features)
        feat = {k: v for k, v in feat_all.items() if k in scales}
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        entry = {
            "entry_id": entry_id,
            "space_id": space_id,
            "group_id": group_id,
            "base_policy": base_policy,
            "patch_kind": patch_kind,
            "patch_path": patch_rel,
            "theta_space": theta_space or {},
            "theta_group": theta_group or {},
            "features": feat,
            "feature_center": feat,
            "feature_scale": {k: float(scales.get(k, 1.0)) for k in feat},
            "edits": edits or [],
            "success_stats": success_stats or {"trials": 0, "success": 0},
            "created": now,
            "last_validated": now,
            "version": 1,
            "valid": True,
            "notes": notes,
        }
        self.index["entries"].append(entry)
        self._save_index()
        return entry

    # ----- lookup -----
    def _distance(
        self, features: Dict[str, Any], entry: Dict[str, Any]
    ) -> Tuple[float, int, List[str]]:
        feat = _clean_features(features)
        center = _clean_features(entry.get("feature_center", entry.get("features", {})))
        scales = entry.get("feature_scale", {}) or {}
        common = sorted(set(feat.keys()) & set(center.keys()))
        zs = []
        used = []
        for k in common:
            if k not in DEFAULT_FEATURE_SCALES:
                continue
            scale = float(scales.get(k, DEFAULT_FEATURE_SCALES.get(k, 1.0)))
            if not np.isfinite(scale) or scale <= 0:
                continue
            zs.append((feat[k] - center[k]) / scale)
            used.append(k)
        if not used:
            return float("inf"), 0, []
        dist = float(np.sqrt(np.mean(np.square(zs))))
        return dist, len(used), used

    def find_candidates(
        self,
        space_id: str,
        group_id: Optional[str] = None,
        patch_kind: Optional[str] = None,
        valid_only: bool = True,
    ) -> List[Dict[str, Any]]:
        out = []
        for e in self.index["entries"]:
            if e.get("space_id") != space_id:
                continue
            if group_id is not None and e.get("group_id") != group_id:
                continue
            if patch_kind is not None and e.get("patch_kind") != patch_kind:
                continue
            if valid_only and not e.get("valid", True):
                continue
            out.append(e)
        return out

    def lookup(
        self,
        features: Optional[Dict[str, Any]],
        space_id: str,
        patch_kind: Optional[str] = None,
        group_id: Optional[str] = None,
        threshold: float = 1.5,
        min_shared_features: int = 2,
    ) -> List[Dict[str, Any]]:
        results = []
        for e in self.find_candidates(space_id, group_id=group_id, patch_kind=patch_kind):
            dist, n_shared, used = self._distance(features or {}, e)
            if n_shared < min_shared_features:
                continue
            if dist <= threshold:
                results.append(
                    {
                        "entry": e,
                        "entry_id": e["entry_id"],
                        "group_id": e["group_id"],
                        "distance": dist,
                        "n_shared": n_shared,
                        "used_features": used,
                    }
                )
        results.sort(key=lambda r: r["distance"])
        return results

    def nearest(
        self,
        features: Optional[Dict[str, Any]],
        space_id: str,
        patch_kind: Optional[str] = None,
        min_shared_features: int = 2,
    ) -> Optional[Dict[str, Any]]:
        best = None
        for e in self.find_candidates(space_id, patch_kind=patch_kind):
            dist, n_shared, used = self._distance(features or {}, e)
            if n_shared < min_shared_features:
                continue
            if best is None or dist < best["distance"]:
                best = {
                    "entry": e,
                    "entry_id": e["entry_id"],
                    "group_id": e["group_id"],
                    "distance": dist,
                    "n_shared": n_shared,
                    "used_features": used,
                }
        return best

    def verify_before_reuse(
        self,
        entry: Dict[str, Any],
        features: Dict[str, Any],
        threshold: float = 1.5,
        min_shared_features: int = 2,
    ) -> Dict[str, Any]:
        dist, n_shared, used = self._distance(features, entry)
        ok = bool(dist <= threshold and n_shared >= min_shared_features and entry.get("valid", True))
        return {
            "ok": ok,
            "distance": dist,
            "threshold": threshold,
            "n_shared": n_shared,
            "used_features": used,
        }

    # ----- stats / invalidation -----
    def update_stats(self, entry_id: str, success: bool, trials: int = 1) -> Dict[str, Any]:
        for e in self.index["entries"]:
            if e["entry_id"] == entry_id:
                stats = e.setdefault("success_stats", {"trials": 0, "success": 0})
                stats["trials"] += int(trials)
                if success:
                    stats["success"] += int(trials)
                e["last_validated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                self._save_index()
                return e
        raise KeyError(entry_id)

    def record_result(self, entry_id: str, trials: int, successes: int) -> Dict[str, Any]:
        for e in self.index["entries"]:
            if e["entry_id"] == entry_id:
                stats = e.setdefault("success_stats", {"trials": 0, "success": 0})
                stats["trials"] += int(trials)
                stats["success"] += int(successes)
                e["last_validated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                self._save_index()
                return e
        raise KeyError(entry_id)

    def invalidate_space(self, space_id: str, reason: str = "") -> int:
        count = 0
        for e in self.index["entries"]:
            if e.get("space_id") == space_id and e.get("valid", True):
                e["valid"] = False
                e["invalidated_reason"] = reason
                count += 1
        if count:
            self._save_index()
        return count

    def invalidate_group(self, space_id: str, group_id: str, reason: str = "") -> int:
        count = 0
        for e in self.index["entries"]:
            if (
                e.get("space_id") == space_id
                and e.get("group_id") == group_id
                and e.get("valid", True)
            ):
                e["valid"] = False
                e["invalidated_reason"] = reason
                count += 1
        if count:
            self._save_index()
        return count

    def load_entry_policy(self, entry: Dict[str, Any]) -> PolicyMLP:
        return load_policy(self.root / entry["patch_path"])

    def summary(self) -> List[Dict[str, Any]]:
        return [
            {
                "entry_id": e["entry_id"],
                "space_id": e["space_id"],
                "group_id": e["group_id"],
                "patch_kind": e["patch_kind"],
                "valid": e.get("valid", True),
                "success_stats": e.get("success_stats", {}),
                "features": e.get("feature_center", {}),
            }
            for e in self.index["entries"]
        ]
