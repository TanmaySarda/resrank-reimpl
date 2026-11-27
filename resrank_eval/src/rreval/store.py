"""On-disk results store. One small JSON file per (snapshot, dataset), so results are never recomputed and several
processes can write at the same time without touching each other's files.

    entries/<snapshot_id>/<dataset>.json   nDCG@10 and the per-query values
    candidates/<dataset>.bm25.run          the BM25 top-100 candidates every snapshot is reranked from (kept so every
                                           snapshot, in every session, sees exactly the same candidates)
    index/v<N>.json                        which snapshots a checkpoint-dataset version contained
    logs/<run>/v<N>.jsonl                  the training log found in that version (for loss-vs-nDCG analysis)
    logs/<run>/plan.json                   the run's saved training plan (samples, optimizer steps)
    errors/v<N>.txt                        why a version could not be evaluated
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

from rreval.core.io_utils import read_json, write_json


MIN_SCHEMA = 2    # entries written before the ranking fix (schema 1) hold BM25's nDCG for every snapshot: re-evaluate them


def _current(p: Path) -> bool:
    try:
        return read_json(p).get("schema", 1) >= MIN_SCHEMA
    except (OSError, ValueError):
        return False


class ResultsStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def entry_path(self, snapshot_id: str, dataset: str) -> Path:
        return self.root / "entries" / snapshot_id / f"{dataset}.json"

    def has(self, snapshot_id: str, dataset: str) -> bool:
        p = self.entry_path(snapshot_id, dataset)
        return p.exists() and _current(p)

    def write_entry(self, snapshot_id: str, dataset: str, payload: dict) -> None:
        write_json(self.entry_path(snapshot_id, dataset), payload)

    def entries(self) -> Iterator[dict]:
        for p in sorted((self.root / "entries").glob("*/*.json")):
            e = read_json(p)
            if e.get("schema", 1) >= MIN_SCHEMA:
                yield e

    def candidates_path(self, dataset: str) -> Path:
        return self.root / "candidates" / f"{dataset}.bm25.run"

    def index_path(self, version: int) -> Path:
        return self.root / "index" / f"v{version}.json"

    def read_index(self, version: int) -> Optional[dict]:
        p = self.index_path(version)
        return read_json(p) if p.exists() else None

    def write_index(self, version: int, snapshot_ids: list[str]) -> None:
        write_json(self.index_path(version), {"version": version, "snapshots": snapshot_ids})

    def log_path(self, run: str, version: int) -> Path:
        return self.root / "logs" / run / f"v{version}.jsonl"

    def plan_path(self, run: str) -> Path:
        return self.root / "logs" / run / "plan.json"

    def write_error(self, version: int, text: str) -> None:
        p = self.root / "errors" / f"v{version}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def clear_error(self, version: int) -> None:
        (self.root / "errors" / f"v{version}.txt").unlink(missing_ok=True)
