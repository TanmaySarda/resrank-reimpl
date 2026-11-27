"""What the report computes from stored results (no model, no GPU):

* the training chain (stage 1 steps, then stage 2 steps continue from where stage 1 ended)
* loss-vs-nDCG correlation for all three losses, with controls for the shared time trend
* improvement tables (stage end vs stage start / BM25 / untrained) with paired bootstraps over queries
* significance between consecutive snapshots and the plateau of each run

Everything uses the per-query nDCG stored with every result, so differences are paired by query. The intervals
cover query sampling only; there is one training run per stage, so training-seed variance is not included.
"""
from __future__ import annotations

import numpy as np

from rreval.stats import (Resampler, partial_spearman, permutation_p, spearman, spearman_ci, summarize_boot,
                          verdict)
from rreval.trainlog import LOSS_KEYS, smoothed_loss

DEFAULT_CHAIN = ("stage1_full", "stage2_e2rank")
WINDOWS = (25, 50, 100)
TIE_EPS = 1e-4                 # per-query nDCG within this counts as a tie
BM25_ID, UNTRAINED_ID = "bm25__baseline__step0", "untrained__baseline__step0"


def order_key(w: dict) -> tuple:
    return (w["step"], w["kind"] == "final")


# ---- the chain ------------------------------------------------------------------------------------------------
def chain_layout(wide_rows: list[dict], recs_by_run: dict, chain: list[str]) -> tuple[dict, dict, list[str]]:
    """offsets[run]: where the run starts on the shared x-axis. A run starts at the newest snapshot of the run before it
    (that is the checkpoint the next stage is initialised from). Returns (offsets, ends, notes); ends[run] is the
    run's newest snapshot."""
    snaps: dict[str, list[dict]] = {}
    for w in wide_rows:
        if w["kind"] != "baseline":
            snaps.setdefault(w["run"], []).append(w)
    ends = {run: max(v, key=order_key) for run, v in snaps.items()}
    offsets, notes, off = {}, [], 0
    for k, run in enumerate(chain):
        if k > 0:
            prev = chain[k - 1]
            if prev in ends:
                off += ends[prev]["step"]
                last = max((r["step"] for r in recs_by_run.get(prev, [])), default=0)
                if last > ends[prev]["step"]:
                    notes.append(f"{prev}: its log runs to step {last} but its newest snapshot is step {ends[prev]['step']}; "
                                 f"{run} starts from the snapshot, so log steps after {ends[prev]['step']} are not drawn.")
            else:
                last = max((r["step"] for r in recs_by_run.get(prev, [])), default=0)
                off += last
                notes.append(f"{prev}: no evaluated snapshot, so {run} is placed after its last logged step ({last}).")
        offsets[run] = off
    return offsets, ends, notes


def points_for_run(rows: list[dict], common: list[str], recs: list[dict], offset: int, window: int) -> list[dict]:
    pts = []
    for w in sorted(rows, key=order_key):
        if w["mean_ndcg10"] == "":
            continue
        pts.append({"snapshot": w["snapshot"], "run": w["run"], "kind": w["kind"], "step": w["step"],
                    "gstep": offset + w["step"], "mean": w["mean_ndcg10"],
                    "per_ds": {d: w.get(d) for d in common},
                    "loss": {k: smoothed_loss(recs, w["step"], window, k) for k in LOSS_KEYS}})
    return pts


# ---- loss vs nDCG ---------------------------------------------------------------------------------------------
def _loss_stats(sel: list[dict], key: str, recs: list[dict], n_boot: int, n_perm: int) -> dict:
    out: dict = {"n": len(sel)}
    if len(sel) < 3:
        return out
    loss, nd, steps = [p["loss"][key] for p in sel], [p["mean"] for p in sel], [p["step"] for p in sel]
    out.update(spearman=spearman(loss, nd), p_value=permutation_p(loss, nd, n_perm), rho_ci=spearman_ci(loss, nd, n_boot),
               partial_spearman_given_step=partial_spearman(loss, nd, steps))
    d_loss = [b - a for a, b in zip(loss, loss[1:])]
    d_nd = [b - a for a, b in zip(nd, nd[1:])]
    if out["spearman"] is None:
        why = []
        if len(set(loss)) == 1:
            last = max((r["step"] for r in recs if key in r), default=None)
            why.append(f"the smoothed {key} loss is {loss[0]:.4f} at every snapshot (training log ends at step {last}; "
                       f"snapshot steps {min(steps)}-{max(steps)})")
        if len(set(nd)) == 1:
            why.append(f"mean nDCG@10 is {nd[0]:.4f} at every snapshot (are these snapshots the same weights?)")
        out["no_rho_reason"] = "; ".join(why) or "one side is constant"
    out["delta_spearman"] = {"n_pairs": len(d_loss), "spearman": spearman(d_loss, d_nd)}
    half = sel[len(sel) // 2:]
    if len(half) >= 3:
        lh, nh = [p["loss"][key] for p in half], [p["mean"] for p in half]
        out.update(n_second_half=len(half), spearman_second_half=spearman(lh, nh), p_value_second_half=permutation_p(lh, nh, n_perm))
    ds = list(sel[0]["per_ds"])
    out["per_dataset_spearman"] = {d: spearman(loss, [p["per_ds"][d] for p in sel]) for d in ds
                                   if all(p["per_ds"].get(d) is not None for p in sel)}
    sens = {}
    for w in WINDOWS:
        vals = [smoothed_loss(recs, p["step"], w, key) for p in sel]
        if all(v is not None for v in vals):
            sens[str(w)] = spearman(vals, nd)
    out["window_sensitivity"] = sens
    i, j = min(range(len(sel)), key=lambda t: loss[t]), max(range(len(sel)), key=lambda t: nd[t])
    out["min_loss_pick"] = {"step": steps[i], "ndcg": nd[i], "best_step": steps[j], "best_ndcg": nd[j], "regret": nd[j] - nd[i]}
    return out


def analyze_run(pts: list[dict], recs: list[dict], n_boot: int = 1000, n_perm: int = 5000) -> dict:
    """Correlation of the smoothed training loss at each snapshot with the snapshot's mean nDCG@10, for each loss.
    The top-level spearman/p_value/... keys are those of the total loss (kept for compatibility)."""
    by_loss = {}
    for key in LOSS_KEYS:
        sel = [p for p in pts if p["loss"][key] is not None]
        by_loss[key] = _loss_stats(sel, key, recs, n_boot, n_perm)
    info: dict = {"n_snapshots": by_loss["total"]["n"], "by_loss": by_loss}
    for k in ("spearman", "p_value", "n_second_half", "spearman_second_half", "p_value_second_half", "per_dataset_spearman"):
        if k in by_loss["total"]:
            info[k] = by_loss["total"][k]
    return info


# ---- paired comparisons ---------------------------------------------------------------------------------------
def compare(pq: dict, a: str, b: str, datasets: list[str], rs: Resampler) -> dict:
    """a minus b, per dataset and averaged over the datasets ('macro_mean'), paired by query.
    wins/losses/ties count queries whose nDCG differs by more than TIE_EPS."""
    out, boots, means_a, means_b, diffs = {}, [], [], [], []
    for d in datasets:
        qa, qb = pq.get((a, d)), pq.get((b, d))
        if not qa or not qb:
            continue
        qids = sorted(set(qa) & set(qb))
        if not qids:
            continue
        x, y = np.array([qa[q] for q in qids], float), np.array([qb[q] for q in qids], float)
        diff = x - y
        boot = rs.boot_means(d, diff)
        s = summarize_boot(diff.mean(), boot)
        s.update(n_queries=len(qids), mean_a=float(x.mean()), mean_b=float(y.mean()), wins=int((diff > TIE_EPS).sum()),
                 losses=int((diff < -TIE_EPS).sum()), ties=int((np.abs(diff) <= TIE_EPS).sum()), verdict=verdict(s["ci_low"], s["ci_high"]))
        out[d] = s
        boots.append(boot); means_a.append(x.mean()); means_b.append(y.mean()); diffs.append(diff.mean())
    if out:
        macro = summarize_boot(float(np.mean(diffs)), np.mean(boots, axis=0))
        macro.update(n_queries=sum(v["n_queries"] for v in out.values()), mean_a=float(np.mean(means_a)), mean_b=float(np.mean(means_b)),
                     wins="", losses="", ties="", verdict=verdict(macro["ci_low"], macro["ci_high"]), datasets=list(out))
        out["macro_mean"] = macro
    return out


def _flat(label: str, a: str, b: str, stats: dict) -> list[dict]:
    rows = []
    for d, s in stats.items():
        rel = round(100 * s["diff"] / s["mean_b"], 2) if s["mean_b"] else ""
        rows.append({"comparison": label, "a": a, "b": b, "dataset": d, "n_queries": s["n_queries"],
                     "mean_a": round(s["mean_a"], 5), "mean_b": round(s["mean_b"], 5), "diff": round(s["diff"], 5),
                     "ci_low": round(s["ci_low"], 5), "ci_high": round(s["ci_high"], 5),
                     "prob_a_better": round(s["prob_a_better"], 4), "wins": s["wins"], "losses": s["losses"],
                     "ties": s["ties"], "rel_gain_pct": rel, "verdict": s["verdict"]})
    return rows


def improvement_rows(pq: dict, chain: list[str], ends: dict, datasets: list[str], rs: Resampler) -> list[dict]:
    """For each stage: its newest snapshot vs the checkpoint it started from (stage 1: the untrained model), vs BM25,
    and (later stages) vs the untrained model."""
    have = {s for s, _ in pq}
    rows, prev = [], None
    for run in chain:
        if run not in ends:
            continue
        end = ends[run]["snapshot"]
        start = ends[prev]["snapshot"] if prev in ends else (UNTRAINED_ID if UNTRAINED_ID in have else None)
        pairs = []
        if start:
            pairs.append((f"{run}: end vs start", start))
        if BM25_ID in have:
            pairs.append((f"{run}: end vs BM25", BM25_ID))
        if prev is not None and UNTRAINED_ID in have:
            pairs.append((f"{run}: end vs untrained", UNTRAINED_ID))
        for label, b in pairs:
            rows += _flat(label, end, b, compare(pq, end, b, datasets, rs))
        prev = run
    return rows


def consecutive_rows(pq: dict, sequences: list[list[dict]], datasets: list[str], rs: Resampler) -> list[dict]:
    """Each snapshot vs the one before it (same sequence). `verdict` says whether the change is bigger than the noise
    from the choice of test queries."""
    rows = []
    for seq in sequences:
        for a, b in zip(seq, seq[1:]):
            for r in _flat(f"{a['run']}@{a['step']} -> {b['run']}@{b['step']}", b["snapshot"], a["snapshot"],
                           compare(pq, b["snapshot"], a["snapshot"], datasets, rs)):
                r.update(from_gstep=a["gstep"], to_gstep=b["gstep"], boundary=a["run"] != b["run"])
                rows.append(r)
    return rows


def plateau(pq: dict, snaps: list[dict], datasets: list[str], rs: Resampler) -> dict:
    """Earliest snapshot after which no later snapshot of the run is clearly better (mean over the datasets, paired
    bootstrap over queries, 95% interval, no correction for the many comparisons)."""
    snaps = sorted(snaps, key=order_key)
    out: dict = {"n_snapshots": len(snaps)}
    scored = [s for s in snaps if s["mean"] != ""]
    if not scored:
        return out
    best = max(scored, key=lambda s: s["mean"])
    out.update(best_step=best["step"], best_snapshot=best["snapshot"], best_mean=best["mean"],
               last_step=scored[-1]["step"], last_mean=scored[-1]["mean"])
    if len(scored) < 3:
        return out
    for i, a in enumerate(scored):
        later_better = [b for b in scored[i + 1:]
                        if compare(pq, b["snapshot"], a["snapshot"], datasets, rs).get("macro_mean", {}).get("verdict") == "better"]
        if not later_better:
            out.update(plateau_step=a["step"], plateau_snapshot=a["snapshot"], plateau_mean=a["mean"])
            break
    return out
