"""Figures. All x-axes are the shared training axis: stage 1 steps, then stage 2 steps continue from where stage 1 ended."""
from __future__ import annotations

from typing import Optional

from rreval.analysis import BM25_ID, UNTRAINED_ID, order_key
from rreval.trainlog import LOSS_KEYS, loss_curve

LOSS_STYLE = {"total": ("tab:red", "-"), "infonce": ("tab:orange", "--"), "ranknet": ("tab:purple", "-.")}          # scatter panels
LOSS_GREY = {"total": ("#4d4d4d", "-"), "infonce": ("#808080", "--"), "ranknet": ("#222222", ":")}      # combined graph: greys, so they do not clash with the dataset colours


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _fmt(v, spec=".2f") -> str:
    return "n/a" if v is None else format(v, spec)


def _boundaries(ax, chain, offsets, text=True):
    for run in chain[1:]:
        ax.axvline(offsets[run], color="gray", lw=1.4, alpha=0.8)
        if text:
            ax.text(offsets[run], 0.99, f" {run} starts", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8, color="gray")


def _robust_ylim(ax, vals, skip_frac=0.05, pad=0.08):
    """y-limits from the values after the first `skip_frac` of them (the steep start of training would otherwise squash
    the rest of the curve). Says so on the axis if the start is cut off."""
    vals = [v for v in vals if v is not None]
    if len(vals) < 4:
        return
    body = vals[int(len(vals) * skip_frac):] or vals
    lo, hi = min(body), max(body)
    span = (hi - lo) or abs(hi) * 0.05 or 1.0
    lo, hi = lo - pad * span, hi + pad * span
    ax.set_ylim(lo, hi)
    top = max(vals)
    if top > hi:
        ax.text(0.005, 0.97, f"start off scale (up to {top:.2f})", transform=ax.transAxes, ha="left", va="top",
                fontsize=7, color="gray")


def _ref_line(ax, y, label, data_lo, data_hi, ls=":", where=0.02):
    """Horizontal reference line if it is within the data range (plus a margin); otherwise a note in the corner, so a far-away
    baseline (the untrained model is ~0.2 below everything) does not set the scale."""
    if y is None:
        return
    span = max(data_hi - data_lo, 1e-3)
    if data_lo - 0.1 * span <= y <= data_hi + 0.1 * span:
        ax.axhline(y, color="gray", lw=1, ls=ls, label=label)
    else:
        ax.text(0.99, where if y < data_lo else 0.98, f"{label}: {y:+.3f} (off scale)", transform=ax.transAxes,
                ha="right", va="bottom" if y < data_lo else "top", fontsize=7, color="gray")


def _warmup_outliers(wide_rows, runs) -> dict:
    """The first snapshot of a run when it is far below all later ones (taken during warm-up, e.g. step 40 at -0.2 while
    the rest sit within 0.03 of each other). Such a point would set the y-range and flatten every other point, so the
    plots leave it out of the scale and label it at the edge. Returns {snapshot id: mean nDCG@10}."""
    out = {}
    for run in runs:
        ws = sorted((w for w in wide_rows if w["run"] == run and w["kind"] != "baseline" and w["mean_ndcg10"] != ""),
                    key=order_key)
        if len(ws) < 4:
            continue
        rest = [w["mean_ndcg10"] for w in ws[1:]]
        spread = max(rest) - min(rest)
        if ws[0]["mean_ndcg10"] < min(rest) - 2 * max(spread, 0.005):
            out[ws[0]["snapshot"]] = ws[0]["mean_ndcg10"]
    return out


def _ylim_with_note(ax, inside, notes, pad=0.1):
    """y-range from `inside` only; `notes` (text lines) describe points left below it."""
    inside = [v for v in inside if v is not None]
    if not inside:
        return
    lo, hi = min(inside), max(inside)
    m = pad * ((hi - lo) or 0.01)
    ax.set_ylim(lo - m, hi + m)
    if notes:
        ax.text(0.01, 0.015, "\n".join(notes), transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color="dimgray")


def _chain_snapshots(wide_rows, chain, offsets):
    return sorted((w for r in chain for w in wide_rows if w["run"] == r and w["kind"] != "baseline" and w["mean_ndcg10"] != ""),
                  key=lambda w: (offsets[w["run"]] + w["step"], w["kind"] == "final"))


def plot_combined(out, common, wide_rows, chain, offsets, ends, recs_by_run, window, vs_bm25=None) -> str:
    """Top: nDCG@10 gain over BM25 for every dataset and their mean (0 = BM25), so differences of 0.01 are visible even
    though the datasets sit between 0.3 and 0.7. Below: one panel per training loss, each with its own scale."""
    plt = _plt()
    vs_bm25 = vs_bm25 or {}
    seq = _chain_snapshots(wide_rows, chain, offsets)
    base = {w["snapshot"]: w for w in wide_rows if w["kind"] == "baseline"}
    bm = base.get(BM25_ID, {})
    fig, axes = plt.subplots(1 + len(LOSS_KEYS), 1, figsize=(13, 10.5), sharex=True,
                             gridspec_kw={"height_ratios": [3.2] + [1] * len(LOSS_KEYS)})
    ax = axes[0]
    xs = [offsets[w["run"]] + w["step"] for w in seq]
    cmap = plt.get_cmap("tab10")

    def gain(w, d):
        c = vs_bm25.get(w["snapshot"], {}).get(d)
        if c is not None:
            return c["diff"]
        if d == "macro_mean":
            return w["mean_ndcg10"] - bm["mean_ndcg10"] if bm.get("mean_ndcg10", "") != "" else None
        return w[d] - bm[d] if d in bm and d in w else None

    for i, d in enumerate(common):
        ys = [gain(w, d) for w in seq]
        lab = f"{d} (BM25 {bm[d]:.3f})" if d in bm else d
        ax.plot(xs, ys, marker="o", ms=3.5, lw=1.3, color=cmap(i), alpha=0.85, label=lab)
    ys = [gain(w, "macro_mean") for w in seq]
    lo = [vs_bm25.get(w["snapshot"], {}).get("macro_mean", {}).get("ci_low") for w in seq]
    hi = [vs_bm25.get(w["snapshot"], {}).get("macro_mean", {}).get("ci_high") for w in seq]
    ax.plot(xs, ys, color="black", lw=2.4, marker="s", ms=4, label="mean of the datasets")
    if all(v is not None for v in lo + hi) and lo:
        ax.fill_between(xs, lo, hi, color="black", alpha=0.10, lw=0, label="mean: 95% interval (paired, over queries)")
    ax.axhline(0, color="gray", lw=1.2, ls="--", label="BM25")
    u = base.get(UNTRAINED_ID)
    if u and bm and u.get("mean_ndcg10", "") != "" and bm.get("mean_ndcg10", "") != "":
        shown = [v for v in [*ys, *(gain(w, d) for w in seq for d in common), *(lo if lo and None not in lo else []),
                             *(hi if hi and None not in hi else []), 0.0] if v is not None]
        warm = _warmup_outliers(wide_rows, chain)
        inner = [v for w in seq if w["snapshot"] not in warm
                 for v in [gain(w, "macro_mean"), *(gain(w, d) for d in common),
                           vs_bm25.get(w["snapshot"], {}).get("macro_mean", {}).get("ci_low"),
                           vs_bm25.get(w["snapshot"], {}).get("macro_mean", {}).get("ci_high")] if v is not None] + [0.0]
        if warm:
            shown = inner
        _ref_line(ax, u["mean_ndcg10"] - bm["mean_ndcg10"], "untrained model (mean)", min(shown), max(shown))
        if warm:
            notes = [f"{w['run']} step {w['step']} (warm-up): mean gain {gain(w, 'macro_mean'):+.3f}, below the plot ↓"
                     for w in seq if w["snapshot"] in warm]
            _ylim_with_note(ax, inner, notes)
    ax.set_ylabel("nDCG@10 minus BM25\n(0 = BM25; per dataset and mean)")
    ax.grid(alpha=0.25)
    _boundaries(ax, chain, offsets)
    ax.set_title("Gain in nDCG@10 over BM25 per snapshot, and the training losses (stage 1, then stage 2)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)

    for lax, key in zip(axes[1:], LOSS_KEYS):
        allv = []
        for k, run in enumerate(chain):
            recs = recs_by_run.get(run) or []
            limit = ends[run]["step"] if run in ends and k + 1 < len(chain) else None
            steps, vals = loss_curve(recs, window, key)
            if limit is not None:
                kept = [(s_, v) for s_, v in zip(steps, vals) if s_ <= limit]
                steps, vals = [s_ for s_, _ in kept], [v for _, v in kept]
            if steps:
                lax.plot([offsets[run] + s_ for s_ in steps], vals, color=LOSS_STYLE[key][0], lw=1.1)
                allv += vals
        _robust_ylim(lax, allv)
        lax.set_ylabel(f"{key}\nloss", fontsize=9)
        lax.grid(alpha=0.25)
        _boundaries(lax, chain, offsets, text=False)
    axes[-1].set_xlabel(f"training step (stage 1, then stage 2 continuing from where stage 1 ended); "
                        f"losses: mean of the last {window} logged steps")
    fig.tight_layout()
    fig.savefig(out / "ndcg_and_loss_vs_step.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "ndcg_and_loss_vs_step.png"


def plot_ndcg_vs_step(out, rows, common, wide_rows, chain, extras, offsets, vs_bm25=None) -> str:
    """One panel per dataset and one for the mean: each snapshot's nDCG@10 minus BM25, with the paired 95% interval over
    queries as error bars. The y-range is set by these points and their intervals, not by the spread of the datasets."""
    plt = _plt()
    vs_bm25 = vs_bm25 or {}
    base = {w["snapshot"]: w for w in wide_rows if w["kind"] == "baseline"}
    bm = base.get(BM25_ID, {})
    panels = common + ["macro_mean"]
    cols = min(3, len(panels))
    nrows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(5.2 * cols, 3.8 * nrows), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ax, name in zip(axes.flat, panels):
        def point(w, off):
            c = vs_bm25.get(w["snapshot"], {}).get(name)
            return (off + w["step"], c["diff"], c["ci_low"], c["ci_high"]) if c else None

        prev_last, span, notes = None, [0.0], []
        warm = _warmup_outliers(wide_rows, chain + list(extras))
        for k, run in enumerate(chain):
            ws = sorted((w for w in wide_rows if w["run"] == run and w["kind"] != "baseline"), key=order_key)
            pts = [p for p in (point(w, offsets[run]) for w in ws) if p]
            if not pts:
                continue
            col = cmap(k)
            for w, p in zip([w for w in ws if point(w, offsets[run])], pts):
                if w["snapshot"] in warm:
                    notes.append(f"step {w['step']} (warm-up): {p[1]:+.3f} ↓")
                else:
                    span += [p[2], p[3]]
            if prev_last:
                ax.plot([prev_last[0], pts[0][0]], [prev_last[1], pts[0][1]], color=col, lw=1, ls=":")
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts],
                        yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                        color=col, marker="o", ms=3, lw=1.3, elinewidth=0.8, capsize=2, alpha=0.9, label=run)
            prev_last = pts[-1]
        for j, run in enumerate(extras):
            pts = [p for p in (point(w, 0) for w in wide_rows if w["run"] == run and w["kind"] != "baseline") if p]
            if pts:
                span += [p[2] for p in pts] + [p[3] for p in pts]
                ax.errorbar([p[0] for p in pts], [p[1] for p in pts],
                            yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                            marker="x", ls="none", color=cmap(len(chain) + j), capsize=2, label=run)
        ax.axhline(0, color="gray", ls="--", lw=1, label="BM25")
        u = vs_bm25.get(UNTRAINED_ID, {}).get(name)
        if u:
            _ref_line(ax, u["diff"], "untrained", min(span), max(span))
        if notes:
            _ylim_with_note(ax, span, notes)
        _boundaries(ax, chain, offsets, text=False)
        ref = bm.get("mean_ndcg10") if name == "macro_mean" else bm.get(name)
        title = "mean of the datasets" if name == "macro_mean" else name
        ax.set_title(f"{title}  (BM25 = {ref:.3f})" if isinstance(ref, (int, float)) else title, fontsize=10)
        ax.set_xlabel("training step (stage 1, then stage 2)", fontsize=9)
        ax.set_ylabel("nDCG@10 minus BM25", fontsize=9)
        ax.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=7)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle("Gain over BM25 per snapshot, with 95% intervals (paired bootstrap over each dataset's test queries)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "ndcg_vs_step.png", dpi=130)
    plt.close(fig)
    return "ndcg_vs_step.png"


def plot_ndcg_vs_loss(out, curves, corr) -> Optional[str]:
    """One row per run, one column per loss (the x variable differs, so these need separate panels)."""
    plt = _plt()
    runs = [r for r in curves if sum(p["loss"]["total"] is not None for p in curves[r]["points"]) >= 3]
    if not runs:
        return None
    fig, axes = plt.subplots(len(runs), 3, figsize=(15, 3.8 * len(runs)), squeeze=False)
    for row, run in zip(axes, runs):
        for ax, key in zip(row, LOSS_KEYS):
            sel = [p for p in curves[run]["points"] if p["loss"][key] is not None]
            if not sel:
                ax.set_title(f"{run}: no '{key}' in the log")
                continue
            xs_ = sorted(p["loss"][key] for p in sel)
            med = xs_[len(xs_) // 2]
            mad = sorted(abs(x - med) for x in xs_)[len(xs_) // 2] or (abs(med) * 0.01) or 1e-3
            inner = [x for x in xs_ if abs(x - med) <= 8 * mad]
            lo_x, hi_x = min(inner), max(inner)
            pad = 0.08 * ((hi_x - lo_x) or abs(hi_x) * 0.05 or 1.0)
            lo_x, hi_x = lo_x - pad, hi_x + pad
            for p in sel:
                x, y = p["loss"][key], p["mean"]
                if lo_x <= x <= hi_x:
                    ax.scatter([x], [y], color=LOSS_STYLE[key][0])
                    ax.annotate(str(p["gstep"]), (x, y), fontsize=7, xytext=(3, 2), textcoords="offset points")
                else:                                    # off scale: arrow at the edge, labelled with step and loss
                    edge = hi_x if x > hi_x else lo_x
                    ax.scatter([edge], [y], marker=">" if x > hi_x else "<", color=LOSS_STYLE[key][0], s=50)
                    ax.annotate(f"step {p['gstep']} (loss {x:.2f}) →" if x > hi_x else f"← step {p['gstep']} (loss {x:.2f})",
                                (edge, y), fontsize=7, ha="right" if x > hi_x else "left", va="top",
                                xytext=(-8 if x > hi_x else 8, -6), textcoords="offset points", color="dimgray")
            ax.set_xlim(lo_x, hi_x)
            ys_in = [p["mean"] for p in sel if lo_x <= p["loss"][key] <= hi_x]
            if ys_in and len(ys_in) < len(sel):
                lo_y, hi_y = min(ys_in), max(ys_in)
                m = 0.12 * ((hi_y - lo_y) or 0.01)
                ax.set_ylim(lo_y - m, hi_y + m)
                for p in sel:                     # an off-scale point is drawn at the corner, with its values in the label
                    if not lo_x <= p["loss"][key] <= hi_x and not lo_y - m <= p["mean"] <= hi_y + m:
                        ax.annotate(f"step {p['gstep']}: loss {p['loss'][key]:.2f}, nDCG {p['mean']:.3f} (off scale)",
                                    (0.99, 0.02), xycoords="axes fraction", ha="right", va="bottom", fontsize=7, color="dimgray")
            st = corr["runs"][run]["by_loss"][key]
            if st.get("spearman") is not None:
                title = f"{run} · {key}: rho = {_fmt(st.get('spearman'))}, p = {_fmt(st.get('p_value'), '.3f')}, n = {st['n']}"
            elif len(sel) < 3:
                title = f"{run} · {key}: too few points (n = {len(sel)})"
            else:
                title = f"{run} · {key}: no correlation, nDCG or loss constant (n = {len(sel)})"
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.25)
            ax.set_xlabel(f"smoothed training loss ({key}) at the snapshot")
            ax.set_ylabel("mean nDCG@10")
    fig.tight_layout()
    fig.savefig(out / "ndcg_vs_loss.png", dpi=130)
    plt.close(fig)
    return "ndcg_vs_loss.png"
