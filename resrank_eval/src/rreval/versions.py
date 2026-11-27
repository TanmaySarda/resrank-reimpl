"""Finding checkpoints inside a downloaded dataset version."""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from rreval.store import ResultsStore


@dataclass(frozen=True)
class Snapshot:
    path: Path
    run: str         # e.g. stage1_full, stage2_e2rank
    kind: str        # "latest" (a periodic snapshot) or "final"
    step: int

    @property
    def id(self) -> str:
        return f"{self.run}__{self.kind}__step{self.step}"


def find_snapshots(root: str | Path) -> list[Snapshot]:
    """Every folder under root holding a complete checkpoint: encoder/, reranker/ and train_state.json."""
    root = Path(root)
    found = []
    for state in sorted(root.rglob("train_state.json")):
        d = state.parent
        if d.name == "latest.old":      # the trainer's rotated backup of `latest`, not a snapshot of its own
            continue
        if not ((d / "encoder" / "config.json").exists() and (d / "reranker" / "config.json").exists()):
            continue
        kind = "latest" if d.name == "latest" else "final"
        run = d.parent.name if kind == "latest" else d.name
        found.append(Snapshot(d, run, kind, int(json.loads(state.read_text())["step"])))
    return found


def dedupe(snaps: list[Snapshot]) -> list[Snapshot]:
    """The same snapshot can appear in several versions (and twice inside one); keep one of each id."""
    seen, out = set(), []
    for s in sorted(snaps, key=lambda s: (s.run, s.step, s.kind)):
        if s.id not in seen:
            seen.add(s.id)
            out.append(s)
    return out


def parse_versions(spec: str) -> list[int]:
    """'1-23' or '1,3,5-7' -> [1, 3, 5, 6, 7]"""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def copy_logs(root: str | Path, store: ResultsStore, version: int) -> int:
    """Keep each run's training log from this version (they grow over versions; the report uses the longest) and its
    plan.json. Returns the number of logs copied."""
    n = 0
    for log in Path(root).rglob("train_log.jsonl"):
        dest = store.log_path(log.parent.name, version)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(log, dest)
        n += 1
    for plan in Path(root).rglob("plan.json"):          # the saved plan is identical in every version; keep the newest copy
        dest = store.plan_path(plan.parent.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan, dest)
    return n
