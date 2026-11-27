"""Training-log helpers: smoothed loss at a step, the whole smoothed curve, the longest stored log, the saved plan."""
from __future__ import annotations

import json
from typing import Optional

from rreval.store import ResultsStore

LOSS_KEYS = ("total", "infonce", "ranknet")      # total = lambda * infonce + ranknet


def _by_step(records: list[dict], key: str) -> dict[int, float]:
    """step -> loss. A resumed run logs some steps twice; the later record wins."""
    out: dict[int, float] = {}
    for r in records:
        if not r.get("oom_skipped") and key in r:
            out[r["step"]] = r[key]
    return out


def smoothed_loss(records: list[dict], step: int, window: int = 50, key: str = "total") -> Optional[float]:
    """Mean training loss over the `window` logged steps up to `step`."""
    by_step = _by_step(records, key)
    steps = sorted(s for s in by_step if s <= step)[-window:]
    return sum(by_step[s] for s in steps) / len(steps) if steps else None


def loss_curve(records: list[dict], window: int = 50, key: str = "total") -> tuple[list[int], list[float]]:
    """smoothed_loss at every logged step (same numbers, one pass)."""
    by_step = _by_step(records, key)
    steps = sorted(by_step)
    vals, run = [], 0.0
    for i, s in enumerate(steps):
        run += by_step[s]
        if i >= window:
            run -= by_step[steps[i - window]]
        vals.append(run / min(i + 1, window))
    return steps, vals


def start_loss(records: list[dict], first: int = 5, key: str = "total") -> Optional[float]:
    """Mean loss over the first `first` logged steps (the loss of the untrained model, roughly)."""
    by_step = _by_step(records, key)
    vals = [by_step[s] for s in sorted(by_step)[:first]]
    return sum(vals) / len(vals) if vals else None


def longest_log(store: ResultsStore, run: str) -> list[dict]:
    logs = sorted((store.root / "logs" / run).glob("v*.jsonl"), key=lambda p: p.stat().st_size, reverse=True)
    if not logs:
        return []
    return [json.loads(l) for l in logs[0].read_text().splitlines() if l.strip()]


def load_plan(store: ResultsStore, run: str) -> dict:
    p = store.plan_path(run)
    return json.loads(p.read_text()) if p.exists() else {}


def samples_per_step(plan: dict) -> Optional[float]:
    n, s = plan.get("n_samples"), plan.get("optimizer_steps")
    return n / s if n and s else None
