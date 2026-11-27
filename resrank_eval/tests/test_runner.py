import json

import pytest
import torch

from conftest import make_model
from helpers import fake_version, toy_beir
from rreval import datasets as D
from rreval import runner as R
from rreval.store import ResultsStore

SET = R.EvalSettings()
QUIET = lambda m: None  # noqa: E731


@pytest.fixture
def prepared(tmp_path):
    D.REGISTRY["toy"] = D.EvalSet("toy", True, 30)
    D.REGISTRY["toy2"] = D.EvalSet("toy2", True, 30)
    toy_beir(tmp_path / "data", "toy", n_docs=30)
    toy_beir(tmp_path / "data", "toy2", n_docs=20, n_test=3)
    store = ResultsStore(tmp_path / "res")
    yield store, {n: D.prepare(n, tmp_path / "data", store) for n in ("toy", "toy2")}
    for n in ("toy", "toy2", "toy3"):
        D.REGISTRY.pop(n, None)


def test_rerank_dataset_matches_scoring_the_candidates_directly(prepared):
    store, prep = prepared
    model = make_model().eval()
    p = prep["toy"]
    run = R.rerank_dataset(model, p, SET)
    assert set(run) == set(p.queries)
    docs = [d for d, _ in p.candidates["q1"]]
    with torch.no_grad():
        direct = model.rerank([p.queries["q1"]], [[p.texts[d] for d in docs]])["scores"][0, :len(docs)].float().tolist()
    assert [d for d, _ in run["q1"]] == docs
    assert [s for _, s in run["q1"]] == pytest.approx(direct, abs=1e-4)              # same scores as encoding on the fly


def test_evaluate_model_and_bm25_write_complete_entries(prepared):
    store, prep = prepared
    R.evaluate_bm25(prep, store, SET, log=QUIET)
    e = next(x for x in store.entries() if x["snapshot"] == "bm25__baseline__step0" and x["dataset"] == "toy")
    assert e["n_queries"] == 4 and 0.0 <= e["ndcg10"] <= 1.0 and set(e["per_query"]) == {"q0", "q1", "q2", "q3"}
    R.evaluate_bm25(prep, store, SET, log=QUIET)                                       # idempotent
    meta = {"snapshot": "m__latest__step9", "run": "m", "kind": "latest", "step": 9, "version": 2}
    R.evaluate_model(make_model().eval(), meta, prep, store, SET, log=QUIET)
    entry = json.loads(store.entry_path("m__latest__step9", "toy2").read_text())
    assert entry["step"] == 9 and entry["version"] == 2 and entry["eval"]["max_passage_len"] == 256
    assert entry["ndcg10"] == pytest.approx(sum(entry["per_query"].values()) / len(entry["per_query"]), abs=1e-4)


class Harness:
    """Fake download / load / cleanup for collect()."""

    def __init__(self, tmp_path, versions):
        self.tmp, self.versions, self.downloads, self.loads, self.cleanups = tmp_path, versions, [], [], 0

    def download(self, v):
        self.downloads.append(v)
        spec = self.versions[v]
        if spec is None:
            raise RuntimeError("network down")
        return fake_version(self.tmp / f"dl{v}", spec["layout"], spec.get("log_steps", 0))

    def load(self, path):
        step = json.loads((path / "train_state.json").read_text())["step"]
        self.loads.append(("stage1" if path.name == "stage1" else path.parent.name, step))
        return make_model().eval()

    def cleanup(self, root):
        self.cleanups += 1


def test_collect_evaluates_skips_dedupes_and_survives_failures(prepared, tmp_path):
    store, prep = prepared
    h = Harness(tmp_path, {1: {"layout": {"stage1": 125}},
                           2: {"layout": {"stage1": 125, "stage1_full/latest": 40}, "log_steps": 40},   # stage1 repeats from v1
                           3: None,                                                                       # a failing version
                           4: {"layout": {"stage1_full/latest": 80}, "log_steps": 80}})
    args = (["toy", "toy2"], store, prep, h.download, h.load, h.cleanup, SET)
    stats = R.collect([1, 2, 3, 4], *args, log=QUIET)
    assert stats == {"versions_done": 3, "versions_skipped": 0, "versions_failed": 1}
    assert sorted(h.loads) == [("stage1", 125), ("stage1_full", 40), ("stage1_full", 80)]        # stage1 was loaded only once
    assert {e["snapshot"] for e in store.entries()} == {"stage1__final__step125", "stage1_full__latest__step40", "stage1_full__latest__step80"}
    assert len(list(store.entries())) == 6                                                      # 3 snapshots x 2 datasets
    assert "network down" in (tmp_path / "res/errors/v3.txt").read_text() and h.cleanups == 3
    assert store.log_path("stage1_full", 4).exists()
    # Second pass: finished versions are skipped without downloading; the failed one is retried.
    h.versions[3] = {"layout": {"stage1_full/latest": 60}}
    before = len(h.downloads)
    stats2 = R.collect([1, 2, 3, 4], *args, log=QUIET)
    assert h.downloads[before:] == [3] and stats2 == {"versions_done": 1, "versions_skipped": 3, "versions_failed": 0}
    assert not (tmp_path / "res/errors/v3.txt").exists()
    # A dataset added later is evaluated for old versions too: they are downloaded again, only the new numbers computed.
    D.REGISTRY["toy3"] = D.EvalSet("toy3", True, 10)
    toy_beir(tmp_path / "data", "toy3", n_docs=15, n_test=2)
    prep3 = {"toy3": D.prepare("toy3", tmp_path / "data", store)}
    loads_before = len(h.loads)
    R.collect([1], ["toy", "toy3"], store, {**prep, **prep3}, h.download, h.load, h.cleanup, SET, log=QUIET)
    assert store.has("stage1__final__step125", "toy3") and h.downloads[-1] == 1 and len(h.loads) == loads_before + 1


def test_a_run_is_scored_by_its_scores_not_by_its_stored_order():
    from rreval.metrics import evaluate_run, ranked_docs
    qrels = {"q": {"rel": 1}}
    bm25_order = [("junk1", 0.1), ("junk2", 0.2), ("rel", 0.9)]          # reranker scores, listed in BM25 order
    assert ranked_docs(bm25_order)[0] == "rel"
    assert evaluate_run({"q": bm25_order}, qrels)["mean"] == 1.0
    assert ranked_docs([("a", float("nan")), ("b", 0.0)]) == ["b", "a"]     # NaN goes last
