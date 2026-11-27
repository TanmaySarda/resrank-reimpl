import json
import zipfile
from pathlib import Path

from rreval.core.io_utils import write_jsonl

WORDS = "red green blue yellow purple orange black white brown pink grey silver gold copper iron zinc".split()


def toy_beir(root: Path, name="toy", n_docs=30, n_test=4, n_train_only=2):
    """A small BEIR-format dataset where query i is about word i and document i contains that word."""
    d = root / name
    (d / "qrels").mkdir(parents=True, exist_ok=True)
    docs = [{"_id": f"d{i}", "title": f"title {WORDS[i % len(WORDS)]}",
             "text": f"{WORDS[i % len(WORDS)]} {WORDS[(i + 3) % len(WORDS)]} document number {i} about topics"} for i in range(n_docs)]
    qs = [{"_id": f"q{i}", "text": f"what about {WORDS[i % len(WORDS)]}"} for i in range(n_test + n_train_only)]
    write_jsonl(d / "corpus.jsonl", docs)
    write_jsonl(d / "queries.jsonl", qs)
    (d / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n" + "".join(f"q{i}\td{i}\t1\n" for i in range(n_test)))
    return d


def fake_version(root: Path, layout: dict, log_steps=0):
    """layout maps a relative checkpoint folder (e.g. 'stage1_full/latest') to its training step."""
    for rel, step in layout.items():
        d = root / rel
        for part in ("encoder", "reranker"):
            (d / part).mkdir(parents=True, exist_ok=True)
            (d / part / "config.json").write_text("{}")
        (d / "train_state.json").write_text(json.dumps({"step": step}))
    if log_steps:
        run = next(iter(layout)).split("/")[0]
        (root / run).mkdir(exist_ok=True)
        (root / run / "train_log.jsonl").write_text("\n".join(json.dumps({"step": s, "total": 2.0 - s / 100}) for s in range(1, log_steps + 1)))
    return root


def make_zip(path: Path, name="toy"):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{name}/corpus.jsonl", '{"_id": "d0", "title": "t", "text": "red text"}\n')
        z.writestr(f"{name}/queries.jsonl", '{"_id": "q0", "text": "red"}\n')
        z.writestr(f"{name}/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq0\td0\t1\n")
