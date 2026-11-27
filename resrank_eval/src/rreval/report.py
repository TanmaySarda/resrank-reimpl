"""Tables, plots and analyses computed from the results store (no model or GPU needed).

Outputs in the report folder:
  results_long.csv      one row per (snapshot, dataset) with a bootstrap interval
  summary_wide.csv      one row per snapshot, one column per dataset
  snapshot_table.csv    per snapshot: step, shared-axis step, samples seen, the three smoothed losses, nDCG per dataset
  improvement.csv/.json stage end vs stage start / BM25 / untrained, paired bootstrap over queries
  consecutive.csv       each snapshot vs the one before, with a verdict
  correlation.json      loss-vs-nDCG for total, infonce and ranknet (+ gains: best step, plateau)
  ndcg_and_loss_vs_step.png, ndcg_vs_step.png, ndcg_vs_loss.png
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from rreval.analysis import (BM25_ID, DEFAULT_CHAIN, compare, analyze_run, chain_layout, consecutive_rows, improvement_rows, order_key,
                             plateau, points_for_run)
from rreval.stats import Resampler, mean_ci, permutation_p, spearman          # noqa: F401  (re-exported)
from rreval.store import ResultsStore
from rreval.trainlog import LOSS_KEYS, load_plan, longest_log, samples_per_step, smoothed_loss, start_loss  # noqa: F401


def build_rows(entries: list[dict], n_boot: int = 1000) -> list[dict]:
    rows = []
    for e in entries:
        m, lo, hi = mean_ci(e["per_query"].values(), n_boot)
        rows.append({"snapshot": e["snapshot"], "run": e["run"], "kind": e["kind"], "step": e["step"],
                     "version": e["version"], "dataset": e["dataset"], "ndcg10": round(m, 5), "ci_low": round(lo, 5),
                     "ci_high": round(hi, 5), "n_queries": e["n_queries"]})
    return sorted(rows, key=lambda r: (r["run"], r["step"], r["dataset"]))


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def make_report(store: ResultsStore, out_dir: str | Path, window: int = 50, n_boot: int = 1000, plots: bool = True,
                chain: list[str] | tuple[str, ...] = DEFAULT_CHAIN) -> dict:
    """`chain`: the runs that follow each other, in order (stage 2 starts from the end of stage 1). Runs not in the chain
    (e.g. an earlier small test run) are still tabulated and drawn, but not linked to it."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries = list(store.entries())
    rows = build_rows(entries, n_boot)
    if not rows:
        raise FileNotFoundError(f"no results under {store.root}/entries")
    _write_csv(out / "results_long.csv", rows, list(rows[0]))
    pq = {(e["snapshot"], e["dataset"]): e["per_query"] for e in entries}

    trained = [r for r in rows if r["kind"] != "baseline"]
    by_ds: dict[str, set] = {}
    for r in trained:
        by_ds.setdefault(r["dataset"], set()).add(r["snapshot"])
    all_snaps = {r["snapshot"] for r in trained}
    common = sorted(ds for ds, snaps in by_ds.items() if snaps == all_snaps)        # datasets every snapshot was run on
    wide: dict[str, dict] = {}
    for r in rows:
        w = wide.setdefault(r["snapshot"], {"snapshot": r["snapshot"], "run": r["run"], "kind": r["kind"],
                                            "step": r["step"], "version": r["version"]})
        w[r["dataset"]] = r["ndcg10"]
    for w in wide.values():
        vals = [w[d] for d in common if d in w]
        w["mean_ndcg10"] = round(sum(vals) / len(vals), 5) if vals else ""
    wide_rows = sorted(wide.values(), key=lambda w: (w["run"], w["step"]))
    fields = ["snapshot", "run", "kind", "step", "version"] + sorted({r["dataset"] for r in rows}) + ["mean_ndcg10"]
    _write_csv(out / "summary_wide.csv", wide_rows, fields)

    runs = sorted({w["run"] for w in wide_rows if w["kind"] != "baseline"})
    chain_runs = [r for r in chain if r in runs] or list(runs)
    extras = [r for r in runs if r not in chain_runs]
    recs_by_run = {run: longest_log(store, run) for run in runs}
    offsets, ends, notes = chain_layout(wide_rows, recs_by_run, chain_runs)
    for run in extras:
        offsets[run] = 0

    corr: dict = {"datasets_averaged": common, "loss_window": window, "chain": chain_runs, "offsets": offsets, "runs": {}}
    curves, table = {}, []
    for run in runs:
        recs = recs_by_run[run]
        pts = points_for_run([w for w in wide_rows if w["run"] == run], common, recs, offsets[run], window)
        curves[run] = {"records": recs, "points": pts}
        corr["runs"][run] = analyze_run(pts, recs, n_boot)
        sps = samples_per_step(load_plan(store, run))
        for p in pts:
            table.append({"snapshot": p["snapshot"], "run": run, "kind": p["kind"], "step": p["step"], "global_step": p["gstep"],
                          "samples": round(p["step"] * sps) if sps else "",
                          **{f"loss_{k}": "" if p["loss"][k] is None else round(p["loss"][k], 5) for k in LOSS_KEYS},
                          **p["per_ds"], "mean_ndcg10": p["mean"]})
    table.sort(key=lambda t: (t["global_step"], t["kind"] == "final"))
    _write_csv(out / "snapshot_table.csv", table, ["snapshot", "run", "kind", "step", "global_step", "samples",
                                                   *[f"loss_{k}" for k in LOSS_KEYS], *common, "mean_ndcg10"])

    rs = Resampler(n_boot)
    improvement = improvement_rows(pq, chain_runs, ends, common, rs)
    imp_fields = ["comparison", "a", "b", "dataset", "n_queries", "mean_a", "mean_b", "diff", "ci_low", "ci_high", "prob_a_better",
                  "wins", "losses", "ties", "rel_gain_pct", "verdict"]
    _write_csv(out / "improvement.csv", improvement, imp_fields)
    (out / "improvement.json").write_text(json.dumps(improvement, indent=2), encoding="utf-8")

    sequences = [sorted((p for r in chain_runs for p in curves[r]["points"]), key=lambda p: (p["gstep"], p["kind"] == "final"))]
    sequences += [curves[r]["points"] for r in extras if len(curves[r]["points"]) >= 2]
    consec = consecutive_rows(pq, sequences, common, rs)
    _write_csv(out / "consecutive.csv", consec, ["comparison", "dataset", "from_gstep", "to_gstep", "boundary", *imp_fields[4:]])
    corr["gains"] = {run: plateau(pq, curves[run]["points"], common, rs) for run in runs}
    (out / "correlation.json").write_text(json.dumps(corr, indent=2), encoding="utf-8")

    result = {"rows": len(rows), "snapshots": len(wide_rows), "datasets": common, "chain": chain_runs, "offsets": offsets,
              "notes": notes, "improvement": improvement, "correlation": corr, "files": []}
    # each snapshot minus BM25, paired by query, per dataset and averaged ('macro_mean'): the scale the plots use
    vs_bm25 = {}
    if BM25_ID in {s for s, _ in pq}:
        for w in wide_rows:
            if w["snapshot"] != BM25_ID:
                vs_bm25[w["snapshot"]] = compare(pq, w["snapshot"], BM25_ID, common, rs)
    if plots and common:
        try:
            from rreval import plots as P
            files = [P.plot_combined(out, common, wide_rows, chain_runs, offsets, ends, recs_by_run, window, vs_bm25),
                     P.plot_ndcg_vs_step(out, rows, common, wide_rows, chain_runs, extras, offsets, vs_bm25)]
            f = P.plot_ndcg_vs_loss(out, curves, corr)
            result["files"] = files + ([f] if f else [])
        except ImportError:
            result["files"] = []
    return result


def format_summary(r: dict) -> str:
    """Readable text version of the main results, for the terminal / notebook."""
    L = [f"{r['snapshots']} snapshots, datasets averaged: {', '.join(r['datasets']) or 'none (a snapshot is missing a dataset)'}",
         f"chain: {' -> '.join(r['chain'])}   (offsets on the shared step axis: {r['offsets']})"]
    L += [f"note: {n}" for n in r["notes"]]
    L.append("\nImprovement in nDCG@10 (a - b, paired bootstrap over queries, 95% interval)")
    cur = None
    for x in r["improvement"]:
        if x["comparison"] != cur:
            cur = x["comparison"]
            L.append(f"  {cur}   [a = {x['a']}, b = {x['b']}]")
        wlt = f"  W/L/T {x['wins']}/{x['losses']}/{x['ties']}" if x["wins"] != "" else ""
        L.append(f"    {x['dataset']:<18s} {x['mean_b']:.4f} -> {x['mean_a']:.4f}  {x['diff']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}]  {x['verdict']}{wlt}")
    L.append("\nLoss vs nDCG across snapshots (Spearman rho; partial = after removing the step trend; delta = consecutive changes)")
    for run, info in r["correlation"]["runs"].items():
        for key, st in info["by_loss"].items():
            if "spearman" not in st:
                L.append(f"  {run:<14s} {key:<8s} n={st['n']} (too few points)")
                continue
            f = lambda v: "n/a" if v is None else f"{v:+.2f}"          # noqa: E731
            pv = "n/a" if st.get("p_value") is None else f"{st['p_value']:.3f}"
            regret = st.get("min_loss_pick", {}).get("regret")
            L.append(f"  {run:<14s} {key:<8s} n={st['n']:<3d} rho {f(st.get('spearman'))} (p={pv}) partial {f(st.get('partial_spearman_given_step'))} "
                     f"delta {f(st.get('delta_spearman', {}).get('spearman'))}  min-loss snapshot is "
                     f"{'n/a' if regret is None else f'{regret:.4f}'} nDCG below the best")
            if st.get("no_rho_reason"):
                L.append(f"  {'':<14s} {'':<8s} no correlation: {st['no_rho_reason']}")
    L.append("\nPlateau (earliest snapshot after which no later one is clearly better, mean over datasets)")
    for run, g in r["correlation"]["gains"].items():
        L.append(f"  {run:<14s} best step {g.get('best_step')}, plateau from step {g.get('plateau_step', 'n/a')}, last step {g.get('last_step')}")
    return "\n".join(L)
