"""Table III retrieval comparison: dense search, RRF, one job end to end, the shared job list, the report."""
import json

import numpy as np
import pytest
import torch

from conftest import make_model
from helpers import fake_version, toy_beir
from rreval import datasets as D
from rreval import retrieval as RT
from rreval import runner as R
from rreval.core.io_utils import read_trec_run
from rreval.retrieval_report import load_results, make_retrieval_report
from rreval.store import ResultsStore

QUIET = lambda m: None  # noqa: E731


@pytest.fixture
def toy(tmp_path):
    D.REGISTRY["toy"] = D.EvalSet("toy", True, 30)
    D.REGISTRY["toy2"] = D.EvalSet("toy2", True, 30)
    toy_beir(tmp_path / "data", "toy", n_docs=30)
    toy_beir(tmp_path / "data", "toy2", n_docs=20, n_test=3)
    store = ResultsStore(tmp_path / "res")
    yield tmp_path, store, {n: D.prepare(n, tmp_path / "data", store) for n in ("toy", "toy2")}
    for n in ("toy", "toy2"):
        D.REGISTRY.pop(n, None)


def test_chunked_dense_search_equals_brute_force():
    g = np.random.default_rng(0)
    docs = g.standard_normal((500, 16)).astype("float16")
    q = torch.from_numpy(g.standard_normal((5, 16)).astype("float32"))
    s, i = RT.dense_search(q, docs, top_k=20, device="cpu", doc_chunk=37)
    full = torch.nn.functional.normalize(q, dim=-1) @ torch.nn.functional.normalize(torch.from_numpy(docs).float(), dim=-1).T
    bs, bi = full.topk(20, dim=1)
    assert torch.equal(i, bi)
    torch.testing.assert_close(s, bs)


def test_rrf_ranks_each_input_by_its_scores():
    a = {"q": [("z", 1.0), ("x", 9.0), ("y", 8.0)]}          # stored out of order: ranks come from the scores
    b = {"q": [("y", 1.0), ("w", 0.5)]}
    f = dict(RT.rrf_fuse([a, b], k=60)["q"])
    assert f["y"] == pytest.approx(1 / 62 + 1 / 61) and f["x"] == pytest.approx(1 / 61)
    assert list(dict(RT.rrf_fuse([a, b], k=60)["q"]))[0] == "y"


def test_one_job_end_to_end(toy):
    tmp, store, prep = toy
    model = make_model().eval()
    meta = {"snapshot": "m__final__step5", "run": "m", "kind": "final", "step": 5, "version": 0, "source": "x"}
    res = RT.evaluate_job(model, meta, prep["toy"], tmp / "data", tmp / "res", tmp / "cache", batch_size=8, top_k=10, log=QUIET)
    out = tmp / "res" / "retrieval" / "m__final__step5"
    assert json.loads((out / "toy.json").read_text())["n_docs"] == 30
    for name in ("dense", "hybrid", "reranked_bm25", "reranked_dense", "reranked_hybrid"):
        run = read_trec_run(out / f"toy.{name}.run.gz")
        assert set(run) == set(prep["toy"].queries) and all(len(v) <= 10 for v in run.values())
    assert set(res["first_stage"]) == set(res["reranked"]) == set(res["reranked_rrf_bm25"]) == {"bm25", "dense", "hybrid"}
    assert set(res["reranked"]["dense"]) == set(prep["toy"].qrels)
    assert not list((tmp / "cache").rglob("*.npy"))                       # the index is removed once results exist
    assert RT.has_result(tmp / "res", "m__final__step5", "toy")
    # dense candidates come from the whole corpus; reranking keeps exactly the candidates it was given
    dense = read_trec_run(out / "toy.dense.run.gz")
    rr = read_trec_run(out / "toy.reranked_dense.run.gz")
    assert all({d for d, _ in rr[q]} == {d for d, _ in dense[q]} for q in dense)


def test_bm25_rerank_from_the_full_index_matches_the_main_evaluation(toy):
    """The 'BM25' cell of the table must be the same number the version evaluation stores for that snapshot."""
    tmp, store, prep = toy
    model = make_model().eval()
    meta = {"snapshot": "m__final__step5", "run": "m", "kind": "final", "step": 5, "version": 0}
    res = RT.evaluate_job(model, meta, prep["toy"], tmp / "data", tmp / "res", None, batch_size=8, log=QUIET)
    main = R.evaluate_run(R.rerank_dataset(model, prep["toy"], R.EvalSettings()), prep["toy"].qrels, "ndcg", 10)
    assert res["means"]["reranked"]["bm25"] == pytest.approx(main["mean"], abs=1e-4)


def _models(specs, calls):
    def resolve_for(spec):
        def resolve():
            calls.append(spec)
            return ({"snapshot": f"{spec}__final__step1", "run": spec, "kind": "final", "step": 1, "version": 0},
                    lambda: make_model().eval(), lambda: None)
        return resolve
    return [(s, resolve_for(s)) for s in specs]


def test_two_workers_share_the_job_list_and_finished_models_are_not_loaded_again(toy):
    tmp, store, prep = toy
    kw = dict(datasets=["toy", "toy2"], prepared=lambda d: prep[d], data_dir=tmp / "data", results=tmp / "res",
              lock_dir=tmp / "locks", cache_dir=None, batch_size=8, log=QUIET)
    calls = []
    s1 = RT.run_jobs(_models(["a", "b"], calls), **kw)
    s2 = RT.run_jobs(_models(["a", "b"], calls), **kw)           # a second worker: every job is claimed or done
    assert s1["done"] == 4 and s2["done"] == 0 and s1["failed"] == s2["failed"] == 0
    calls.clear()
    s3 = RT.run_jobs(_models(["a", "b"], calls), **{**kw, "lock_dir": tmp / "fresh_locks"})
    assert calls == [] and s3["skipped"] == 4                      # known spec, all done: not resolved (no download)


def test_a_failing_job_is_recorded_and_the_rest_continue(toy):
    tmp, store, prep = toy

    def prepared(d):
        if d == "toy":
            raise RuntimeError("broken dataset")
        return prep[d]
    stats = RT.run_jobs(_models(["a"], []), ["toy", "toy2"], prepared, tmp / "data", tmp / "res", tmp / "locks",
                        None, 8, log=QUIET)
    assert stats == {"done": 1, "skipped": 0, "failed": 1}
    assert "broken dataset" in (tmp / "res" / "retrieval" / "errors" / "a__final__step1.toy.txt").read_text()


def test_resolve_model_prefers_the_final_weights_and_downloads_handle_at_version(tmp_path, monkeypatch):
    from rreval import cli
    root = fake_version(tmp_path / "ck", {"stage2_x": 750, "stage2_x/latest": 746})
    meta, load, cleanup = cli.resolve_model(str(root / "stage2_x"), R.EvalSettings(), tmp_path / "dl", 0)
    assert meta["snapshot"] == "stage2_x__final__step750" and meta["version"] == 0
    got = {}
    monkeypatch.setattr(R, "make_kaggle_downloader",
                        lambda h, c, g: (lambda v: got.setdefault("v", (h, v)) and root, lambda p: got.setdefault("clean", True)))
    meta, _, cleanup = cli.resolve_model("me/ckpts@23", R.EvalSettings(), tmp_path / "dl", 0)
    cleanup()
    assert got["v"] == ("me/ckpts", 23) and got["clean"] and meta["version"] == 23
    with pytest.raises(FileNotFoundError):
        cli.resolve_model(str(tmp_path / "nothing"), R.EvalSettings(), tmp_path / "dl", 0)


def test_report_tables_and_tests(toy):
    tmp, store, prep = toy
    for run, seed in (("causal", 1), ("bidir", 2)):
        torch.manual_seed(seed)
        model = make_model().eval()
        for ds in ("toy", "toy2"):
            RT.evaluate_job(model, {"snapshot": f"{run}__final__step9", "run": run, "kind": "final", "step": 9, "version": 0},
                            prep[ds], tmp / "data", tmp / "res", None, batch_size=8, log=QUIET)
    assert set(load_results(tmp / "res")) == {"causal__final__step9", "bidir__final__step9"}
    t = make_retrieval_report(tmp / "res", tmp / "rep", {"causal": "Causal", "bidir": "Bidir"}, "causal", "bidir",
                              n_boot=200)
    rr = {(r["Retriever"], r["Reranker"]): r for r in t["reranked"]}
    assert len(rr) == 6 and all(rr[k]["Avg"] is not None for k in rr)
    assert rr["BM25", "Causal"]["Avg"] == pytest.approx((rr["BM25", "Causal"]["toy"] + rr["BM25", "Causal"]["toy2"]) / 2, abs=1e-4)
    names = {x["comparison (a - b)"] for x in t["tests"]}
    assert "BM25: Bidir - Causal" in names and "Bidir on Dense + BM25 (RRF), fused with BM25 - Causal on BM25" in names
    assert any(x["dataset"] == "Avg" for x in t["tests"])
    fs = {(r["Metric"], r["Retriever"], r["Encoder"]) for r in t["first_stage"]}
    assert ("R@100", "BM25", "-") in fs and ("nDCG@10", "Dense (own encoder)", "Bidir") in fs
    assert (tmp / "rep" / "tables.md").read_text().count("###") == 4


def test_cli_retrieval_and_report(toy, monkeypatch):
    from rreval import cli
    tmp, store, prep = toy
    root = fake_version(tmp / "ck", {"stage2_y": 3})
    monkeypatch.setattr(R, "load_snapshot_model", lambda path, settings: make_model().eval())
    cli.main(["retrieval", "--results", str(tmp / "res"), "--data-dir", str(tmp / "data"), "--datasets", "toy",
              "--model", str(root / "stage2_y"), "--lock-dir", str(tmp / "locks"), "--cache-dir", str(tmp / "cache"),
              "--doc-batch-size", "8"])
    assert RT.has_result(tmp / "res", "stage2_y__final__step3", "toy")
    cli.main(["retrieval-report", "--results", str(tmp / "res"), "--out", str(tmp / "rep"), "--label", "stage2_y=Y", "--n-boot", "50"])
    assert "| Dense (own encoder) | Y |" in (tmp / "rep" / "tables.md").read_text()
