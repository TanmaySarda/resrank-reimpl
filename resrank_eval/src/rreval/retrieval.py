"""First-stage retrieval comparison, the paper's Table III: each model reranks the top-100 from
BM25, from Dense (its own encoder over the whole corpus, cosine) and from Dense + BM25 (RRF, K = 60).

One job = one (model, dataset): encode the whole corpus once, retrieve, fuse, rerank the three lists from those same
embeddings, and store per-query numbers in the results folder:

    retrieval/<snapshot>/<dataset>.json            per-query nDCG@10 / Recall@100 of every first stage, reranked list,
                                                   and reranked list fused with BM25; means; timing
    retrieval/<snapshot>/<dataset>.<list>.run.gz   the dense and hybrid candidates and the three reranked lists

Several processes (one per GPU) share one job list: a job is claimed by creating its lock directory (atomic), so no
job runs twice and the GPUs balance themselves. Finished jobs are skipped, so this can be stopped and rerun.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from rreval.core.io_utils import Run, read_json, read_trec_run, write_json
from rreval.datasets import TOP_K, Prepared, iter_corpus
from rreval.metrics import evaluate_run

SCHEMA = 1
KINDS = ("bm25", "dense", "hybrid")
RRF_K = 60


# ---- retrieval and fusion ------------------------------------------------------------------------------------------
@torch.no_grad()
def encode_corpus(model, ids: list[str], texts: list[str], batch_size: int = 64, log: Callable = print,
                  every: int = 200) -> np.ndarray:
    """Raw encoder vectors (what the reranker is fed), fp16 (the model's own output dtype, so nothing is lost),
    rows aligned with ids. Batches are sorted by length so they pad little."""
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), model.encoder.hidden_size), dtype=np.float16)
    t0 = time.time()
    for b, s in enumerate(range(0, len(order), batch_size)):
        rows = order[s:s + batch_size]
        out[rows] = model.encoder.encode([texts[i] for i in rows]).to(torch.float16).cpu().numpy()
        if b and b % every == 0:
            done = s + len(rows)
            rate = done / (time.time() - t0)
            log(f"    encoded {done:,}/{len(texts):,} ({rate:.0f} docs/s, ~{(len(texts) - done) / rate / 60:.0f} min left)")
    if not np.isfinite(out).all():
        raise FloatingPointError("the encoder produced NaN/inf vectors; try --dtype fp32")
    return out


@torch.no_grad()
def encode_queries(model, queries: dict[str, str], batch_size: int = 64) -> tuple[list[str], torch.Tensor]:
    """Query vectors from the encoder in query mode (with its retrieval instruction), as in InfoNCE training."""
    qids = list(queries)
    out = [model.encoder.encode([queries[q] for q in qids[i:i + batch_size]], is_query=True).float().cpu()
           for i in range(0, len(qids), batch_size)]
    return qids, torch.cat(out) if out else torch.zeros(0, model.encoder.hidden_size)


@torch.no_grad()
def dense_search(q_emb: torch.Tensor, doc_emb: np.ndarray, top_k: int = TOP_K, device=None,
                 doc_chunk: int = 65536) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact cosine top-k over all documents, in document chunks. Returns (scores, rows), best first."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    q = F.normalize(q_emb.float(), dim=-1).to(device)
    best_s = torch.full((q.shape[0], 0), float("-inf"), device=device)
    best_i = torch.zeros((q.shape[0], 0), dtype=torch.long, device=device)
    for start in range(0, doc_emb.shape[0], doc_chunk):
        d = F.normalize(torch.from_numpy(np.ascontiguousarray(doc_emb[start:start + doc_chunk])).float().to(device), dim=-1)
        cs, ci = (q @ d.T).topk(min(top_k, d.shape[0]), dim=1)
        best_s, best_i = torch.cat([best_s, cs], 1), torch.cat([best_i, ci + start], 1)
        best_s, order = best_s.topk(min(top_k, best_s.shape[1]), dim=1)
        best_i = best_i.gather(1, order)
    return best_s.cpu(), best_i.cpu()


def rrf_fuse(runs: Sequence[Run], k: int = RRF_K, top_k: int = TOP_K) -> Run:
    """score(d) = sum over runs of 1 / (k + rank of d), ranks from 1 in each run's best-first order."""
    out: Run = {}
    for q in dict.fromkeys(q for run in runs for q in run):
        s: dict[str, float] = defaultdict(float)
        for run in runs:
            ranked = sorted(run.get(q, []), key=lambda x: -x[1])
            for r, (d, _) in enumerate(ranked, 1):
                s[d] += 1.0 / (k + r)
        out[q] = sorted(s.items(), key=lambda x: -x[1])[:top_k]
    return out


@torch.no_grad()
def rerank_lists(model, queries: dict[str, str], candidates: Run, row_of: dict[str, int], emb: np.ndarray,
                 top_k: int = TOP_K) -> Run:
    """Rerank each query's candidates, fed in the order the retriever produced them (best first)."""
    run: Run = {}
    for qid, items in candidates.items():
        if qid not in queries:
            continue
        docs = [d for d, _ in sorted(items, key=lambda x: -x[1])[:top_k]]
        if not docs:
            run[qid] = []
            continue
        e = torch.from_numpy(emb[[row_of[d] for d in docs]].astype(np.float32)).to(model.reranker.device)
        scores = model.rerank_from_embeddings([queries[qid]], [e])["scores"][0, :len(docs)].float().cpu().tolist()
        run[qid] = list(zip(docs, scores))
    bad = sum(1 for items in run.values() for _, s in items if not np.isfinite(s))
    if bad:
        raise FloatingPointError(f"{bad} reranker scores are NaN/inf; try --dtype fp32")
    return run


# ---- one job ---------------------------------------------------------------------------------------------------------
def result_path(results: Path, snapshot_id: str, dataset: str) -> Path:
    return Path(results) / "retrieval" / snapshot_id / f"{dataset}.json"


def has_result(results: Path, snapshot_id: str, dataset: str) -> bool:
    p = result_path(results, snapshot_id, dataset)
    try:
        return p.exists() and read_json(p).get("schema") == SCHEMA
    except (OSError, ValueError):
        return False


def write_run_gz(path: Path, run: Run, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for qid, items in run.items():
            for rank, (d, s) in enumerate(sorted(items, key=lambda x: -x[1]), 1):
                f.write(f"{qid} Q0 {d} {rank} {s:.6f} {tag}\n")
    os.replace(tmp, path)


def _pq(run: Run, qrels, metric: str, k: int) -> dict:
    return {q: round(v, 5) for q, v in evaluate_run(run, qrels, metric, k)["per_query"].items()}


def evaluate_job(model, meta: dict, p: Prepared, data_dir: str | Path, results: Path, cache_dir: Optional[Path],
                 batch_size: int = 64, top_k: int = TOP_K, log: Callable = print) -> dict:
    """Encode p's whole corpus with the model, build the three candidate lists, rerank each, store everything."""
    sid, t0 = meta["snapshot"], time.time()
    ids, texts = [], []
    for i, t in iter_corpus(Path(data_dir) / p.name):
        ids.append(i); texts.append(t)
    cache = Path(cache_dir) / sid / f"{p.name}.npy" if cache_dir else None
    if cache is not None and cache.exists() and (cache.with_suffix(".ids")).exists() \
            and cache.with_suffix(".ids").read_text().split("\n") == ids:
        emb = np.load(cache)
        log(f"  {sid} / {p.name}: reusing the cached index ({len(ids):,} docs)")
    else:
        log(f"  {sid} / {p.name}: encoding {len(ids):,} documents")
        emb = encode_corpus(model, ids, texts, batch_size, log)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, emb)
            cache.with_suffix(".ids").write_text("\n".join(ids))
    del texts
    t_enc = time.time() - t0
    row_of = {d: i for i, d in enumerate(ids)}
    qids, q_emb = encode_queries(model, p.queries)
    scores, rows = dense_search(q_emb, emb, top_k)
    dense = {q: [(ids[r], float(s)) for r, s in zip(rows[i].tolist(), scores[i].tolist())] for i, q in enumerate(qids)}
    first = {"bm25": {q: p.candidates.get(q, []) for q in p.queries}, "dense": dense}
    first["hybrid"] = rrf_fuse([first["bm25"], dense], RRF_K, top_k)
    reranked = {k: rerank_lists(model, p.queries, first[k], row_of, emb, top_k) for k in KINDS}
    fused = {k: rrf_fuse([reranked[k], first["bm25"]], RRF_K, top_k) for k in KINDS}
    out_dir = Path(results) / "retrieval" / sid
    for k in ("dense", "hybrid"):
        write_run_gz(out_dir / f"{p.name}.{k}.run.gz", first[k], k)
    for k in KINDS:
        write_run_gz(out_dir / f"{p.name}.reranked_{k}.run.gz", reranked[k], f"{sid}_{k}")
    res = {
        "schema": SCHEMA, **meta, "dataset": p.name, "n_docs": len(ids), "n_queries": len(p.queries), "top_k": top_k,
        "rrf_k": RRF_K, "encode_seconds": round(t_enc, 1), "seconds": round(time.time() - t0, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "first_stage": {k: {"ndcg10": _pq(first[k], p.qrels, "ndcg", 10), "recall100": _pq(first[k], p.qrels, "recall", 100)}
                        for k in KINDS},
        "reranked": {k: _pq(reranked[k], p.qrels, "ndcg", 10) for k in KINDS},
        "reranked_rrf_bm25": {k: _pq(fused[k], p.qrels, "ndcg", 10) for k in KINDS},
    }
    mean = lambda d: round(sum(d.values()) / max(len(d), 1), 4)      # noqa: E731
    res["means"] = {"first_stage_ndcg10": {k: mean(v["ndcg10"]) for k, v in res["first_stage"].items()},
                    "first_stage_recall100": {k: mean(v["recall100"]) for k, v in res["first_stage"].items()},
                    "reranked": {k: mean(v) for k, v in res["reranked"].items()},
                    "reranked_rrf_bm25": {k: mean(v) for k, v in res["reranked_rrf_bm25"].items()}}
    write_json(result_path(results, sid, p.name), res)
    if cache is not None:                                 # the results are stored: the index is not needed again
        cache.unlink(missing_ok=True)
        cache.with_suffix(".ids").unlink(missing_ok=True)
    (Path(results) / "retrieval" / "errors" / f"{sid}.{p.name}.txt").unlink(missing_ok=True)
    log(f"  {sid} / {p.name}: nDCG@10 reranked bm25 {res['means']['reranked']['bm25']:.4f} | dense "
        f"{res['means']['reranked']['dense']:.4f} | hybrid {res['means']['reranked']['hybrid']:.4f}  "
        f"(R@100 dense {res['means']['first_stage_recall100']['dense']:.3f} vs bm25 "
        f"{res['means']['first_stage_recall100']['bm25']:.3f}; {res['seconds'] / 60:.0f} min)")
    return res


# ---- the job list -----------------------------------------------------------------------------------------------------
def _spec_file(results: Path, spec: str) -> Path:
    return Path(results) / "retrieval" / "specs" / (re.sub(r"[^A-Za-z0-9._-]+", "_", spec).strip("_") + ".json")


def known_snapshot(results: Path, spec: str) -> Optional[str]:
    """Which snapshot a model spec (a folder or handle@version) turned out to be: lets a finished, downloaded model be
    skipped without downloading it again."""
    p = _spec_file(results, spec)
    try:
        return json.loads(p.read_text())["snapshot"] if p.exists() else None
    except (OSError, ValueError, KeyError):
        return None


def remember_snapshot(results: Path, spec: str, snapshot_id: str) -> None:
    write_json(_spec_file(results, spec), {"spec": spec, "snapshot": snapshot_id})


def claim(lock_dir: Path, sid: str, dataset: str) -> bool:
    lock_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(lock_dir / f"{sid}.{dataset}")
        return True
    except FileExistsError:
        return False


def run_jobs(models: list[tuple[str, Callable[[], tuple[dict, Callable[[], object], Callable[[], None]]]]],
             datasets: list[str], prepared: Callable[[str], Prepared], data_dir, results: Path, lock_dir: Path,
             cache_dir: Optional[Path], batch_size: int = 64, log: Callable = print) -> dict:
    """models: [(spec, resolve)], resolve() -> (meta with 'snapshot', load_model(), cleanup()). A model is resolved
    (downloaded if needed) and loaded only when this process claims one of its jobs, and released after them."""
    stats = {"done": 0, "skipped": 0, "failed": 0}
    for spec, resolve in models:
        meta, model, cleanup = None, None, None
        sid = known_snapshot(results, spec)
        if sid and all(has_result(results, sid, ds) for ds in datasets):
            log(f"{spec}: all datasets done ({sid}); not loaded")
            stats["skipped"] += len(datasets)
            continue
        try:
            for ds in datasets:
                if meta is None:
                    meta, load, cleanup = resolve()
                    remember_snapshot(results, spec, meta["snapshot"])
                if has_result(results, meta["snapshot"], ds):
                    stats["skipped"] += 1
                    continue
                if not claim(lock_dir, meta["snapshot"], ds):
                    continue                                    # another process has it
                try:
                    if model is None:
                        log(f"loading {meta['snapshot']} ({spec})")
                        model = load()
                    evaluate_job(model, meta, prepared(ds), data_dir, results, cache_dir, batch_size, log=log)
                    stats["done"] += 1
                except Exception as e:                          # noqa: BLE001 - keep going with the other jobs
                    import traceback
                    err = Path(results) / "retrieval" / "errors" / f"{meta['snapshot']}.{ds}.txt"
                    err.parent.mkdir(parents=True, exist_ok=True)
                    err.write_text(traceback.format_exc())
                    log(f"  {meta['snapshot']} / {ds}: FAILED ({type(e).__name__}: {e}); details in {err}")
                    stats["failed"] += 1
        finally:
            if model is not None:
                del model
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if cleanup is not None:
                cleanup()
    return stats
