"""Dataset registry: append-only, content-addressed, verifiable.

Every shard is registered with the hashes of its inputs and outputs, the config
hash, the seed and the code version. Registry records are the unit of rollback:
a bad pipeline version is reverted by pointing training manifests at the
previous record set, never by mutating data in place.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .util import sha256_file, write_json


class DatasetRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, card: dict[str, Any], tags: dict[str, str] | None = None) -> dict[str, Any]:
        rec = {
            "registry_version": 1,
            "registered_unix": int(time.time()),
            "tags": tags or {},
            "card": card,
        }
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
        return rec

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
        return out

    def latest(self, stage: str | None = None) -> dict[str, Any] | None:
        recs = [r for r in self.records() if stage is None or r["card"].get("stage") == stage]
        return recs[-1] if recs else None

    def verify(self, rec: dict[str, Any]) -> dict[str, bool]:
        """Re-hash registered artefacts. Run nightly; mismatch = page on-call."""
        out = {}
        for side in ("inputs", "outputs"):
            art = rec["card"].get(side, {})
            p, want = art.get("path"), art.get("sha256")
            out[side] = bool(p and want and Path(p).exists() and sha256_file(p) == want)
        return out

    def export_manifest(self, path: str | Path, stage: str) -> dict[str, Any]:
        recs = [r for r in self.records() if r["card"].get("stage") == stage]
        manifest = {
            "stage": stage,
            "records": len(recs),
            "shards": [
                {
                    "path": r["card"]["outputs"]["path"],
                    "sha256": r["card"]["outputs"]["sha256"],
                    "docs": r["card"]["outputs"]["docs"],
                }
                for r in recs
                if r["card"].get("outputs", {}).get("path")
            ],
            "total_docs": sum(r["card"].get("outputs", {}).get("docs", 0) for r in recs),
        }
        write_json(path, manifest)
        return manifest
