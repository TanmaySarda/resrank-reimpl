"""Evaluate checkpoints on the datasets and store the numbers (one JSON per snapshot and dataset)."""
from __future__ import annotations

import gc
import logging
import os
import shutil
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from rreval.datasets import TOP_K, Prepared
from rreval.metrics import evaluate_run
from rreval.store import ResultsStore
from rreval.versions import Snapshot, copy_logs, dedupe, find_snapshots

SCHEMA = 2     # 1: runs were scored in BM25 order (bug: every snapshot got BM25's nDCG); 2: scored by the model's ranking
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


@dataclass
class EvalSettings:
    """Must match what the checkpoints were trained with (passage and query lengths) for results to be comparable."""
    top_k: int = TOP_K
    max_passage_len: int = 256
    max_query_len: int = 128
    dtype: str = "fp16"
    doc_batch_size: int = 32


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_snapshot_model(path: str | Path, settings: EvalSettings):
    from rreval.core.model.resrank import ResRankModel
    model = ResRankModel.load_checkpoint(
        path, dtype=DTYPES[settings.dtype], attn_implementation="sdpa",
        encoder_kwargs={"max_length": settings.max_passage_len, "query_max_length": settings.max_query_len})
    return model.to(_device()).eval()


def load_untrained_model(settings: EvalSettings):
    from rreval.core.model.resrank import ResRankConfig, ResRankModel
    model = ResRankModel.from_pretrained(
        "Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-0.6B", ResRankConfig(), dtype=DTYPES[settings.dtype],
        attn_implementation="sdpa",
        encoder_kwargs={"max_length": settings.max_passage_len, "query_max_length": settings.max_query_len})
    return model.to(_device()).eval()


@torch.no_grad()
def rerank_dataset(model, p: Prepared, settings: EvalSettings) -> dict:
    """Rerank every query's BM25 candidates with the model (candidate order = BM25 order, as in training-time evals)."""
    model.eval()
    qids = [q for q in p.candidates if q in p.queries]
    needed = sorted({d for q in qids for d, _ in p.candidates[q][:settings.top_k]})
    order = sorted(range(len(needed)), key=lambda i: len(p.texts[needed[i]]))       # sorted by length: little padding
    chunks = [model.encoder.encode([p.texts[needed[i]] for i in order[s:s + settings.doc_batch_size]]).float().cpu().numpy()
              for s in range(0, len(order), settings.doc_batch_size)]
    sorted_emb = np.concatenate(chunks) if chunks else np.zeros((0, model.encoder.hidden_size), "float32")
    emb = np.zeros_like(sorted_emb)
    emb[order] = sorted_emb
    row = {d: i for i, d in enumerate(needed)}
    emb_t = torch.from_numpy(emb)
    run = {}
    for qid in qids:
        docs = [d for d, _ in p.candidates[qid][:settings.top_k]]
        if not docs:
            run[qid] = []
            continue
        e = emb_t[[row[d] for d in docs]].to(model.reranker.device)
        scores = model.rerank_from_embeddings([p.queries[qid]], [e])["scores"][0, :len(docs)].float().cpu().tolist()
        run[qid] = list(zip(docs, scores))
    bad = sum(1 for items in run.values() for _, s in items if not np.isfinite(s))
    if bad:
        raise FloatingPointError(f"{p.name}: {bad} of {sum(len(v) for v in run.values())} reranker scores are NaN/inf "
                                 f"(dtype {settings.dtype}); the ranking would be meaningless. Try --dtype fp32.")
    return run


def _payload(meta: dict, ds: str, res: dict, settings: EvalSettings, seconds: float, how: str) -> dict:
    return {"schema": SCHEMA, **meta, "dataset": ds, "metric": "ndcg@10", "ndcg10": round(res["mean"], 5),
            "n_queries": res["n_queries"], "per_query": {q: round(v, 5) for q, v in res["per_query"].items()},
            "eval": {**asdict(settings), "order": "original", "candidates": how},
            "seconds": round(seconds, 1), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}


def evaluate_model(model, meta: dict, prepared: dict[str, Prepared], store: ResultsStore, settings: EvalSettings,
                   log: Callable = print) -> None:
    """Evaluate one loaded model on the datasets in `prepared` and write one entry each. `meta` carries snapshot,
    run, kind, step, version."""
    for ds, p in prepared.items():
        t0 = time.time()
        res = evaluate_run(rerank_dataset(model, p, settings), p.qrels, "ndcg", 10)
        store.write_entry(meta["snapshot"], ds, _payload(meta, ds, res, settings, time.time() - t0,
                                                         "bm25 top-100, k1=0.9 b=0.4, no stemming"))
        log(f"  {meta['snapshot']:<40s} {ds:<18s} nDCG@10 {res['mean']:.4f} ({res['n_queries']} queries, {time.time() - t0:.0f}s)")


def evaluate_bm25(prepared: dict[str, Prepared], store: ResultsStore, settings: EvalSettings, log: Callable = print) -> None:
    sid = "bm25__baseline__step0"
    for ds, p in prepared.items():
        if store.has(sid, ds):
            continue
        res = evaluate_run(p.candidates, p.qrels, "ndcg", 10)
        meta = {"snapshot": sid, "run": "bm25", "kind": "baseline", "step": 0, "version": 0}
        store.write_entry(sid, ds, _payload(meta, ds, res, settings, 0.0, "bm25 top-100 order (no reranking)"))
        log(f"  {sid:<40s} {ds:<18s} nDCG@10 {res['mean']:.4f}")


def _release(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def collect(versions: list[int], datasets: list[str], store: ResultsStore, prepared: dict[str, Prepared],
            download: Callable[[int], Path], load_model: Callable[[Path], object], cleanup: Callable[[Path], None],
            settings: EvalSettings, log: Callable = print) -> dict:
    """Evaluate every snapshot in every listed version that is not already in the store.

    A version whose snapshots were all evaluated on all datasets is skipped without being downloaded again."""
    stats = {"versions_done": 0, "versions_skipped": 0, "versions_failed": 0}
    for v in versions:
        idx = store.read_index(v)
        # An index with no snapshots is never "done": it is what a failed mount or download leaves behind.
        if idx and idx["snapshots"] and all(store.has(sid, ds) for sid in idx["snapshots"] for ds in datasets):
            log(f"version {v}: already evaluated ({len(idx['snapshots'])} snapshot(s)); skipped without downloading")
            stats["versions_skipped"] += 1
            continue
        root: Optional[Path] = None
        try:
            log(f"version {v}: downloading")
            root = download(v)
            snaps = dedupe(find_snapshots(root))
            if not snaps:                      # do not record an empty index: the version must be retried, not skipped
                seen = sorted(str(p.relative_to(root)) for p in Path(root).rglob("*") if p.is_file())[:15]
                raise RuntimeError(f"no complete checkpoint (encoder/, reranker/, train_state.json) found in version {v}; "
                                   f"files seen under {root}: {seen}")
            store.write_index(v, [s.id for s in snaps])
            copy_logs(root, store, v)
            log(f"version {v}: {len(snaps)} snapshot(s): {[s.id for s in snaps]}")
            for snap in snaps:
                todo = {ds: prepared[ds] for ds in datasets if not store.has(snap.id, ds)}
                if not todo:
                    log(f"  {snap.id}: already evaluated (found in an earlier version)")
                    continue
                model = load_model(snap.path)
                try:
                    meta = {"snapshot": snap.id, "run": snap.run, "kind": snap.kind, "step": snap.step, "version": v}
                    evaluate_model(model, meta, todo, store, settings, log)
                finally:
                    _release(model)
            store.clear_error(v)
            stats["versions_done"] += 1
        except Exception:
            store.write_error(v, traceback.format_exc())
            log(f"version {v}: FAILED (details in errors/v{v}.txt); continuing with the next version")
            stats["versions_failed"] += 1
        finally:
            if root is not None:
                cleanup(root)
    return stats


def make_kaggle_downloader(handle: str, cache_dir: str | Path, min_free_gb: float = 12.0):
    """Download one version of a Kaggle dataset at a time into cache_dir; cleanup() deletes it again.

    The handle format 'owner/dataset/versions/N' is kagglehub's documented one, but has not been tested here."""
    cache = Path(cache_dir)

    def download(version: int) -> Path:
        cache.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cache).free / 1e9
        if free < min_free_gb:
            raise RuntimeError(f"only {free:.1f} GB free in {cache}; one checkpoint version needs about {min_free_gb} GB")
        os.environ["KAGGLEHUB_CACHE"] = str(cache)
        # Inside a Kaggle notebook kagglehub does NOT download: it asks Kaggle to mount the dataset version under
        # /kaggle/input (all versions of one dataset share that mount point, and parallel mounts fail with
        # "Error trying to mount/unmount dataset"). This switch makes it download into KAGGLEHUB_CACHE instead.
        os.environ["DISABLE_KAGGLE_CACHE"] = "1"
        logging.disable(logging.INFO)
        try:
            import kagglehub
            return Path(kagglehub.dataset_download(f"{handle}/versions/{version}"))
        finally:
            logging.disable(logging.NOTSET)

    def cleanup(_path: Path) -> None:
        shutil.rmtree(cache, ignore_errors=True)

    return download, cleanup
