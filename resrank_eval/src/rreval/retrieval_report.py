"""Tables for the first-stage retrieval comparison (the paper's Table III layout), from results/retrieval/*/*.json.

    first_stage.csv        nDCG@10 and Recall@100 of the candidates themselves (BM25, and each model's Dense, Hybrid)
    reranked.csv           nDCG@10 after reranking: retriever x reranker, per dataset and Avg
    reranked_rrf_bm25.csv  the reranked lists fused with BM25's ranks (RRF, K = 60)
    tests.csv              paired bootstrap over each dataset's queries (95% intervals)
    tables.md              all four as markdown
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np

from rreval.stats import summarize_boot, verdict

DS_NAMES = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "trec-covid": "TREC-COVID", "webis-touche2020": "Touche",
            "dbpedia-entity": "DBPedia", "fiqa": "FiQA", "arguana": "ArguAna", "scidocs": "SCIDOCS",
            "trec-news": "News", "robust04": "Robust04", "signal1m": "Signal"}
KIND_NAMES = {"bm25": "BM25", "dense": "Dense (own encoder)", "hybrid": "Dense + BM25 (RRF)"}
DS_ORDER = list(DS_NAMES)


def load_results(results: str | Path) -> dict[str, dict[str, dict]]:
    """{snapshot: {dataset: result}} from every stored retrieval result."""
    out: dict[str, dict[str, dict]] = {}
    for p in sorted((Path(results) / "retrieval").glob("*/*.json")):
        if p.parent.name in ("specs", "errors"):
            continue
        r = json.loads(p.read_text())
        out.setdefault(r["snapshot"], {})[r["dataset"]] = r
    return out


def _mean(pq: Optional[dict], qs: list[str]) -> Optional[float]:
    return None if pq is None else sum(pq.get(q, 0.0) for q in qs) / len(qs)


class RetrievalTables:
    def __init__(self, res: dict, labels: dict[str, str], datasets: Optional[list[str]] = None, n_boot: int = 10000):
        self.res, self.n_boot = res, n_boot
        found = {d for by_ds in res.values() for d in by_ds}
        self.datasets = [d for d in (datasets or sorted(found, key=lambda d: (DS_ORDER.index(d) if d in DS_ORDER else 99, d)))]
        # one row per snapshot; labelled by its run name when a label is given for the run
        self.models = {sid: labels.get(next(iter(by_ds.values()))["run"], sid) for sid, by_ds in res.items()}
        self.run_of = {sid: next(iter(by_ds.values()))["run"] for sid, by_ds in res.items()}
        self.qs = {}
        for d in self.datasets:
            for by_ds in res.values():
                if d in by_ds:
                    self.qs[d] = sorted(by_ds[d]["reranked"]["bm25"])
                    break

    def pq(self, sid: str, ds: str, table: str, kind: str, metric: Optional[str] = None) -> Optional[dict]:
        r = self.res.get(sid, {}).get(ds)
        if r is None:
            return None
        x = r[table][kind]
        return x[metric] if metric else x

    def _row(self, labels: dict, get) -> dict:
        row, vals = dict(labels), []
        for d in self.datasets:
            v = _mean(get(d), self.qs[d]) if d in self.qs else None
            row[DS_NAMES.get(d, d)] = None if v is None else round(v, 4)
            vals.append(v)
        row["Avg"] = None if not vals or any(v is None for v in vals) else round(sum(vals) / len(vals), 4)
        return row

    def any_sid(self, ds: str) -> Optional[str]:
        return next((s for s in self.res if ds in self.res[s]), None)

    def first_stage(self) -> list[dict]:
        rows = []
        for metric, name in (("ndcg10", "nDCG@10"), ("recall100", "R@100")):
            rows.append(self._row({"Metric": name, "Retriever": "BM25", "Encoder": "-"},
                                  lambda d, m=metric: self.pq(self.any_sid(d), d, "first_stage", "bm25", m) if self.any_sid(d) else None))
            for kind in ("dense", "hybrid"):
                for sid, label in self.models.items():
                    rows.append(self._row({"Metric": name, "Retriever": KIND_NAMES[kind], "Encoder": label},
                                          lambda d, s=sid, k=kind, m=metric: self.pq(s, d, "first_stage", k, m)))
        return rows

    def reranked(self, table: str = "reranked") -> list[dict]:
        suffix = " + BM25 (RRF)" if table == "reranked_rrf_bm25" else ""
        rows = []
        for kind in ("bm25", "dense", "hybrid"):
            for sid, label in self.models.items():
                rows.append(self._row({"Retriever": KIND_NAMES[kind], "Reranker": label + suffix},
                                      lambda d, s=sid, k=kind: self.pq(s, d, table, k)))
        return rows

    def _boot(self, ds: str, a: Optional[dict], b: Optional[dict]):
        """Paired bootstrap of mean(a - b) over the dataset's queries; the same query resampling for every
        comparison on a dataset (seeded by the dataset), so the Avg row can average the per-dataset resamples."""
        if a is None or b is None:
            return None
        qs = self.qs[ds]
        diff = np.array([a.get(q, 0.0) - b.get(q, 0.0) for q in qs])
        idx = np.random.default_rng(sum(map(ord, ds))).integers(0, len(qs), size=(self.n_boot, len(qs)))
        return diff.mean(), diff[idx].mean(axis=1)

    @staticmethod
    def _row_test(ds_label: str, name: str, observed: float, boot) -> dict:
        s = summarize_boot(observed, boot)
        return {"dataset": ds_label, "comparison (a - b)": name, "diff": round(s["diff"], 4),
                "ci_low": round(s["ci_low"], 4), "ci_high": round(s["ci_high"], 4),
                "verdict": verdict(s["ci_low"], s["ci_high"])}

    def tests(self, causal_run: Optional[str], bidir_run: Optional[str]) -> list[dict]:
        sid_of = {run: sid for sid, run in self.run_of.items()}
        c, b = sid_of.get(causal_run), sid_of.get(bidir_run)
        pairs = []                                       # (name, getter of a, getter of b)
        for sid, label in self.models.items():
            for kind in ("dense", "hybrid"):
                pairs.append((f"{label}: {KIND_NAMES[kind]} - BM25 candidates",
                              lambda d, s=sid, k=kind: self.pq(s, d, "reranked", k),
                              lambda d, s=sid: self.pq(s, d, "reranked", "bm25")))
        if c and b:
            lc, lb = self.models[c], self.models[b]
            for kind in ("bm25", "dense", "hybrid"):
                pairs.append((f"{KIND_NAMES[kind]}: {lb} - {lc}",
                              lambda d, k=kind: self.pq(b, d, "reranked", k), lambda d, k=kind: self.pq(c, d, "reranked", k)))
            for kind in ("bm25", "dense", "hybrid"):
                pairs.append((f"{lb} on {KIND_NAMES[kind]}, fused with BM25 - {lc} on BM25",
                              lambda d, k=kind: self.pq(b, d, "reranked_rrf_bm25", k), lambda d: self.pq(c, d, "reranked", "bm25")))
        out = []
        for name, ga, gb in pairs:
            per = {d: self._boot(d, ga(d), gb(d)) for d in self.datasets if d in self.qs}
            for d, r in per.items():
                if r is not None:
                    out.append(self._row_test(DS_NAMES.get(d, d), name, *r))
            if per and all(r is not None for r in per.values()) and len(per) > 1:
                out.append(self._row_test("Avg", name, float(np.mean([r[0] for r in per.values()])),
                                          np.mean([r[1] for r in per.values()], axis=0)))
        return out


def to_markdown(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)\n"
    cols = list(rows[0])
    fmt = lambda v: "-" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))     # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
                     + ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]) + "\n"


def make_retrieval_report(results: str | Path, out: str | Path, labels: Optional[dict[str, str]] = None,
                          causal: Optional[str] = None, bidir: Optional[str] = None,
                          datasets: Optional[list[str]] = None, n_boot: int = 10000) -> dict:
    t = RetrievalTables(load_results(results), labels or {}, datasets, n_boot)
    tables = {"first_stage": t.first_stage(), "reranked": t.reranked("reranked"),
              "reranked_rrf_bm25": t.reranked("reranked_rrf_bm25"), "tests": t.tests(causal, bidir)}
    titles = {"first_stage": "First stage alone (the candidates): nDCG@10 and Recall@100",
              "reranked": "Reranked top-100 (Table III layout): nDCG@10",
              "reranked_rrf_bm25": "Reranked, then fused with BM25 ranks (RRF, K = 60): nDCG@10",
              "tests": "Paired bootstrap over queries, nDCG@10 (95% interval)"}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    md = []
    for name, rows in tables.items():
        with open(out / f"{name}.csv", "w", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        md.append(f"### {titles[name]}\n\n{to_markdown(rows)}")
    (out / "tables.md").write_text("\n".join(md))
    return tables
