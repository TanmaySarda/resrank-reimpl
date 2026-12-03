"""python -m rreval <command>   (prepare | baselines | run | status | publish | report | retrieval | retrieval-report)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rreval.datasets import PAPER_RUNNABLE, REGISTRY, prepare
from rreval.store import ResultsStore


def _settings(a):
    from rreval.runner import EvalSettings
    return EvalSettings(max_passage_len=a.max_passage_len, max_query_len=a.max_query_len, dtype=a.dtype)


def _prepared(a, store):
    out = {}
    for ds in a.datasets:
        print(f"preparing {ds}", flush=True)
        out[ds] = prepare(ds, a.data_dir, store)
    return out


def cmd_prepare(a):
    store = ResultsStore(a.results)
    for ds in a.datasets:
        p = prepare(ds, a.data_dir, store)
        print(f"{ds}: {len(p.queries)} test queries, {len(p.texts):,} candidate documents", flush=True)


def cmd_baselines(a):
    from rreval.runner import evaluate_bm25, evaluate_model, load_untrained_model
    store, settings = ResultsStore(a.results), _settings(a)
    prepared = _prepared(a, store)
    evaluate_bm25(prepared, store, settings)
    todo = {d: p for d, p in prepared.items() if not store.has("untrained__baseline__step0", d)}
    if todo and not a.no_untrained:
        model = load_untrained_model(settings)
        evaluate_model(model, {"snapshot": "untrained__baseline__step0", "run": "untrained", "kind": "baseline",
                               "step": 0, "version": 0}, todo, store, settings)


def cmd_run(a):
    from rreval.runner import collect, load_snapshot_model, make_kaggle_downloader
    from rreval.versions import parse_versions
    store, settings = ResultsStore(a.results), _settings(a)
    versions = parse_versions(a.versions)
    i, n = (int(x) for x in a.shard.split("/"))
    mine = versions[i::n]
    print(f"shard {i}/{n}: versions {mine}", flush=True)
    prepared = _prepared(a, store)
    download, cleanup = make_kaggle_downloader(a.handle, Path(a.cache_dir) / f"shard{i}", a.min_free_gb)
    stats = collect(mine, a.datasets, store, prepared, download, lambda p: load_snapshot_model(p, settings),
                    cleanup, settings, log=lambda m: print(m, flush=True))
    print("done:", stats, flush=True)


def cmd_status(a):
    store = ResultsStore(a.results)
    entries = list(store.entries())
    snaps = sorted({e["snapshot"] for e in entries})
    print(f"{len(entries)} entries, {len(snaps)} snapshots in {a.results}")
    for ds in a.datasets:
        have = {e["snapshot"] for e in entries if e["dataset"] == ds}
        print(f"  {ds:<18s} {len(have)} snapshots evaluated")
    idx_dir = Path(a.results) / "index"
    missing = []
    for p in sorted(idx_dir.glob("v*.json"), key=lambda p: int(p.stem[1:])):
        d = json.loads(p.read_text())
        for sid in d["snapshots"]:
            for ds in a.datasets:
                if not store.has(sid, ds):
                    missing.append((d["version"], sid, ds))
    print(f"missing (version, snapshot, dataset): {len(missing)}")
    for m in missing[:20]:
        print("   ", m)
    errs = sorted((Path(a.results) / "errors").glob("v*.txt")) if (Path(a.results) / "errors").exists() else []
    if errs:
        print("versions with errors:", [p.stem for p in errs])


def cmd_publish(a):
    from rreval.publish import upload_results, watch
    if a.watch:
        watch(a.handle, a.results, a.watch, a.stop_file)
    else:
        print("uploaded", upload_results(a.handle, a.results, a.notes), "files")


def cmd_report(a):
    from rreval.report import format_summary, make_report
    r = make_report(ResultsStore(a.results), a.out, a.window, n_boot=a.n_boot, chain=a.chain)
    print(format_summary(r))
    print("\nfiles in", a.out, ":", ", ".join(sorted(p.name for p in Path(a.out).iterdir())))


def resolve_model(spec: str, settings, cache_dir: Path, min_free_gb: float, run_filter=None):
    """A model given as a checkpoint folder (e.g. an attached dataset) or as handle@version (downloaded).
    Returns (meta, load(), cleanup()). With several snapshots in the place, the final one (or else the newest) is used."""
    from rreval.runner import load_snapshot_model, make_kaggle_downloader
    from rreval.versions import dedupe, find_snapshots
    cleanup, version = (lambda: None), 0
    if Path(spec).exists():
        root = Path(spec)
    elif "@" in spec:
        handle, v = spec.rsplit("@", 1)
        version = int(v)
        download, drop = make_kaggle_downloader(handle, cache_dir, min_free_gb)
        root = download(version)
        cleanup = lambda: drop(root)                          # noqa: E731
    else:
        raise FileNotFoundError(f"{spec}: neither an existing folder nor handle@version")
    snaps = [s for s in dedupe(find_snapshots(root)) if run_filter is None or s.run == run_filter]
    if not snaps:
        cleanup()
        raise FileNotFoundError(f"{spec}: no complete checkpoint (encoder/, reranker/, train_state.json) found")
    s = max(snaps, key=lambda s: (s.kind == "final", s.step))
    meta = {"snapshot": s.id, "run": s.run, "kind": s.kind, "step": s.step, "version": version, "source": spec}
    return meta, (lambda: load_snapshot_model(s.path, settings)), cleanup


def cmd_retrieval(a):
    from rreval.retrieval import run_jobs
    store, settings = ResultsStore(a.results), _settings(a)
    cache = {}

    def prepared(ds):
        if ds not in cache:
            cache[ds] = prepare(ds, a.data_dir, store)
        return cache[ds]

    w = a.worker
    models = [(spec, lambda spec=spec: resolve_model(spec, settings, Path(a.cache_dir) / f"dl{w}", a.min_free_gb))
              for spec in a.model]
    stats = run_jobs(models, a.datasets, prepared, a.data_dir, Path(a.results), Path(a.lock_dir),
                     None if a.no_index_cache else Path(a.cache_dir) / "index", a.doc_batch_size,
                     log=lambda m: print(f"[worker {w}] {m}" if m.strip() else m, flush=True))
    print(f"[worker {w}] done: {stats}", flush=True)


def cmd_retrieval_report(a):
    from rreval.retrieval_report import make_retrieval_report
    labels = dict(x.split("=", 1) for x in a.label)
    make_retrieval_report(a.results, a.out, labels, a.causal, a.bidir, a.datasets or None, a.n_boot)
    print((Path(a.out) / "tables.md").read_text())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="rreval", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, datasets=True):
        p.add_argument("--results", default="/kaggle/working/results")
        if datasets:
            p.add_argument("--data-dir", default="/kaggle/working/data")
            p.add_argument("--datasets", nargs="*", default=PAPER_RUNNABLE, choices=sorted(REGISTRY))
            p.add_argument("--max-passage-len", type=int, default=256)
            p.add_argument("--max-query-len", type=int, default=128)
            p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])

    p = sub.add_parser("prepare"); common(p); p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("baselines"); common(p); p.add_argument("--no-untrained", action="store_true"); p.set_defaults(fn=cmd_baselines)
    p = sub.add_parser("run"); common(p)
    p.add_argument("--handle", required=True, help="the checkpoints dataset, e.g. tanmaysarda1/resrank-checkpoints")
    p.add_argument("--versions", required=True, help="e.g. 1-23 or 1,3,5-7")
    p.add_argument("--shard", default="0/1", help="i/n: this process evaluates every n-th version starting at i")
    p.add_argument("--cache-dir", default="/kaggle/temp/kh")
    p.add_argument("--min-free-gb", type=float, default=12.0)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("status"); common(p); p.set_defaults(fn=cmd_status)
    p = sub.add_parser("publish"); common(p, datasets=False)
    p.add_argument("--handle", required=True); p.add_argument("--notes", default="")
    p.add_argument("--watch", type=float, default=0, help="seconds between uploads; runs until --stop-file exists")
    p.add_argument("--stop-file", default="/kaggle/working/STOP_PUBLISH"); p.set_defaults(fn=cmd_publish)
    p = sub.add_parser("report"); common(p, datasets=False)
    p.add_argument("--out", default="/kaggle/working/report"); p.add_argument("--window", type=int, default=50)
    p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (intervals, comparisons)")
    p.add_argument("--chain", nargs="*", default=["stage1_full", "stage2_e2rank"],
                   help="runs that follow each other on the shared step axis (stage 2 starts from the end of stage 1)")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("retrieval", help="Table III: rerank BM25, dense and dense+BM25 candidates"); common(p)
    p.add_argument("--model", nargs="+", required=True,
                   help="checkpoint folders (e.g. attached datasets) and/or handle@version, e.g. tanmaysarda1/resrank-checkpoints@23")
    p.add_argument("--worker", type=int, default=0, help="this process's number (log prefix, download folder)")
    p.add_argument("--lock-dir", default="/kaggle/working/retrieval_locks", help="job claims shared by the workers")
    p.add_argument("--cache-dir", default="/kaggle/temp/retrieval", help="downloads and the encoded corpus while a job runs")
    p.add_argument("--no-index-cache", action="store_true", help="do not keep the encoded corpus on disk during a job")
    p.add_argument("--doc-batch-size", type=int, default=64)
    p.add_argument("--min-free-gb", type=float, default=12.0)
    p.set_defaults(fn=cmd_retrieval)
    p = sub.add_parser("retrieval-report"); common(p, datasets=False)
    p.add_argument("--out", default="/kaggle/working/report/retrieval")
    p.add_argument("--label", nargs="*", default=[], help="run=Label, e.g. stage2_e2rank='Stage 2 (causal)'")
    p.add_argument("--causal", default=None, help="run name of the causal reranker, for the tests")
    p.add_argument("--bidir", default=None, help="run name of the bidirectional reranker, for the tests")
    p.add_argument("--datasets", nargs="*", default=[], help="column order (default: every dataset found)")
    p.add_argument("--n-boot", type=int, default=10000)
    p.set_defaults(fn=cmd_retrieval_report)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
