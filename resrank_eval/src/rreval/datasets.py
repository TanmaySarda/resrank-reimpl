"""The evaluation datasets: what can be run, downloading, test queries, and the BM25 candidates."""
from __future__ import annotations

import gc
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from rreval.bm25 import BM25
from rreval.core.io_utils import Qrels, Run, read_jsonl, read_qrels, read_trec_run, write_trec_run
from rreval.store import ResultsStore

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
TOP_K = 100


@dataclass(frozen=True)
class EvalSet:
    name: str
    runnable: bool          # can this code build its own BM25 candidates?
    approx_docs: int
    note: str = ""


REGISTRY = {e.name: e for e in [
    EvalSet("scifact", True, 5_183, "in the paper"),
    EvalSet("nfcorpus", True, 3_633, "in the paper"),
    EvalSet("trec-covid", True, 171_332, "in the paper; BM25 build about 3 min"),
    EvalSet("webis-touche2020", True, 382_545, "in the paper; BM25 build about 10 min and about 5 GB of RAM"),
    EvalSet("arguana", True, 8_674, "optional, not in the paper"),
    EvalSet("scidocs", True, 25_657, "optional, not in the paper"),
    EvalSet("fiqa", True, 57_638, "optional, not in the paper; encoding up to about 50k documents per snapshot is slow"),
    EvalSet("dbpedia-entity", False, 4_635_922, "in the paper; BM25 over 4.6M documents is beyond this BM25. Supply "
                                                "candidates/dbpedia-entity.bm25.run from an external index (Pyserini)"),
    EvalSet("trec-dl-2019", False, 8_841_823, "in the paper; needs a BM25 top-100 run over the MS MARCO passages"),
    EvalSet("trec-dl-2020", False, 8_841_823, "in the paper; needs a BM25 top-100 run over the MS MARCO passages"),
    EvalSet("signal1m", False, 2_866_316, "in the paper; not publicly downloadable"),
    EvalSet("trec-news", False, 594_977, "in the paper; not publicly downloadable"),
    EvalSet("robust04", False, 528_155, "in the paper; not publicly downloadable"),
]}
PAPER_RUNNABLE = ["scifact", "nfcorpus", "trec-covid", "webis-touche2020"]


def safe_extract(zip_path: str | Path, out_dir: str | Path) -> None:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (out_dir / m.filename).resolve()
            if out_dir != target and out_dir not in target.parents:
                raise ValueError(f"unsafe path in zip: {m.filename}")
        z.extractall(out_dir)


def _write_jsonl_from_parquet(files: list[str], out: Path) -> None:
    import json
    import pyarrow.parquet as pq
    with open(out, "w", encoding="utf-8") as f:
        for path in sorted(files):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=20_000):
                for rec in batch.to_pylist():
                    f.write(json.dumps({k: ("" if v is None else v) for k, v in rec.items()}, ensure_ascii=False) + "\n")


def download_beir_hf(name: str, data_dir: str | Path) -> Path:
    """The same BEIR files from the Hugging Face mirror: BeIR/<name> (corpus and queries as parquet) and
    BeIR/<name>-qrels (test.tsv). Written in the layout of the original zip: corpus.jsonl, queries.jsonl, qrels/test.tsv."""
    import shutil
    from huggingface_hub import hf_hub_download, snapshot_download
    d = Path(data_dir) / name
    tmp = Path(data_dir) / f"_{name}_hf"
    snap = Path(snapshot_download(f"BeIR/{name}", repo_type="dataset", local_dir=tmp,
                                  allow_patterns=["corpus/*.parquet", "queries/*.parquet"]))
    corpus = [str(p) for p in snap.glob("corpus/*.parquet")]
    queries = [str(p) for p in snap.glob("queries/*.parquet")]
    if not corpus or not queries:
        raise FileNotFoundError(f"BeIR/{name} on Hugging Face has no corpus/queries parquet files")
    (d / "qrels").mkdir(parents=True, exist_ok=True)
    _write_jsonl_from_parquet(corpus, d / "corpus.jsonl")
    _write_jsonl_from_parquet(queries, d / "queries.jsonl")
    qrels = hf_hub_download(f"BeIR/{name}-qrels", "test.tsv", repo_type="dataset", local_dir=tmp)
    shutil.copyfile(qrels, d / "qrels" / "test.tsv")
    shutil.rmtree(tmp, ignore_errors=True)
    return d


def download_beir(name: str, data_dir: str | Path, zip_path: Optional[str | Path] = None,
                  timeout: float = 60.0, log: Callable = print) -> Path:
    """The original BEIR zip (TU Darmstadt server); if that server cannot be reached, the Hugging Face mirror."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if zip_path is None:
        zip_path = data_dir / f"{name}.zip"
        try:
            with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=timeout) as r, open(zip_path, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
        except OSError as e:          # URLError, timeouts and resets are all OSError
            Path(zip_path).unlink(missing_ok=True)
            log(f"  BEIR server unreachable ({e}); downloading {name} from the Hugging Face mirror (BeIR/{name})")
            d = download_beir_hf(name, data_dir)
            for needed in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"):
                if not (d / needed).exists():
                    raise FileNotFoundError(f"{d / needed} missing after the Hugging Face download")
            return d
    safe_extract(zip_path, data_dir)
    Path(zip_path).unlink(missing_ok=True)
    d = data_dir / name
    for needed in ("corpus.jsonl", "queries.jsonl"):
        if not (d / needed).exists():
            raise FileNotFoundError(f"{d / needed} missing after extraction")
    return d


def doc_text(rec: dict) -> str:
    title, text = (rec.get("title") or "").strip(), (rec.get("text") or "").strip()
    return f"{title} {text}".strip() if title else text


def iter_corpus(d: Path) -> Iterator[tuple[str, str]]:
    for r in read_jsonl(d / "corpus.jsonl"):
        yield str(r["_id"]), doc_text(r)


def load_test_queries(d: Path) -> tuple[dict[str, str], Qrels]:
    """Queries restricted to those with test judgments (qrels/test.tsv), as in the BEIR protocol."""
    qrels = read_qrels(d / "qrels" / "test.tsv")
    queries = {str(r["_id"]): r["text"] for r in read_jsonl(d / "queries.jsonl") if str(r["_id"]) in qrels}
    return queries, qrels


@dataclass
class Prepared:
    name: str
    queries: dict[str, str]
    qrels: Qrels
    candidates: Run                 # BM25 top-100 per query
    texts: dict[str, str]           # text of the candidate documents only


def build_candidates(d: Path, queries: dict[str, str], top_k: int = TOP_K, log: Callable = print) -> Run:
    ids, texts = [], []
    for i, t in iter_corpus(d):
        ids.append(i); texts.append(t)
    log(f"  BM25 over {len(ids):,} documents for {len(queries)} queries")
    bm25 = BM25().fit(ids, texts)
    run = {qid: bm25.search(q, top_k) for qid, q in queries.items()}
    del bm25, ids, texts
    gc.collect()
    return run


def prepare(name: str, data_dir: str | Path, store: ResultsStore, top_k: int = TOP_K, log: Callable = print) -> Prepared:
    """Download if needed, load test queries, load or build the stored BM25 candidates, keep candidate texts."""
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(REGISTRY)}")
    info = REGISTRY[name]
    d = Path(data_dir) / name
    cand_path = store.candidates_path(name)
    if not all((d / f).exists() for f in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")):
        if not (info.runnable or name == "dbpedia-entity"):
            raise FileNotFoundError(f"{name}: not downloadable here. {info.note}")
        log(f"  downloading {name}")
        download_beir(name, data_dir, log=log)
    queries, qrels = load_test_queries(d)
    if cand_path.exists():
        candidates = read_trec_run(cand_path)
    elif info.runnable:
        candidates = build_candidates(d, queries, top_k, log)
        write_trec_run(cand_path, candidates, tag="bm25")
    else:
        raise FileNotFoundError(f"{name}: no stored candidates at {cand_path}. {info.note}")
    needed = {doc for q in queries for doc, _ in candidates.get(q, [])[:top_k]}
    texts = {i: t for i, t in iter_corpus(d) if i in needed}
    missing = needed - texts.keys()
    if missing:
        raise KeyError(f"{name}: {len(missing)} candidate documents are not in the corpus, e.g. {next(iter(missing))}")
    return Prepared(name, queries, qrels, candidates, texts)
