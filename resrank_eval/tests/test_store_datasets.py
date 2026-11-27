import zipfile

import pytest

from helpers import fake_version, make_zip, toy_beir
from rreval import datasets as D
from rreval.core.io_utils import read_trec_run
from rreval.store import ResultsStore
from rreval.versions import Snapshot, copy_logs, dedupe, find_snapshots, parse_versions


def test_store_round_trip_and_idempotence(tmp_path):
    s = ResultsStore(tmp_path)
    assert not s.has("a__latest__step5", "scifact")
    s.write_entry("a__latest__step5", "scifact", {"schema": 2, "snapshot": "a__latest__step5", "dataset": "scifact", "ndcg10": 0.5})
    assert s.has("a__latest__step5", "scifact") and not s.has("a__latest__step5", "nfcorpus")
    assert [e["ndcg10"] for e in s.entries()] == [0.5]
    assert s.read_index(3) is None
    s.write_index(3, ["a__latest__step5"])
    assert s.read_index(3)["snapshots"] == ["a__latest__step5"]
    s.write_error(4, "boom")
    assert (tmp_path / "errors/v4.txt").exists()
    s.clear_error(4)
    assert not (tmp_path / "errors/v4.txt").exists()


def test_find_snapshots_classifies_latest_final_and_ignores_incomplete(tmp_path):
    fake_version(tmp_path, {"stage1_full/latest": 631, "stage2_e2rank": 158, "stage1": 125})
    (tmp_path / "junk" / "latest").mkdir(parents=True)
    (tmp_path / "junk/latest/train_state.json").write_text('{"step": 1}')          # a state file without weights
    snaps = find_snapshots(tmp_path)
    assert {(s.run, s.kind, s.step) for s in snaps} == {("stage1_full", "latest", 631), ("stage2_e2rank", "final", 158), ("stage1", "final", 125)}
    assert {s.id for s in snaps} == {"stage1_full__latest__step631", "stage2_e2rank__final__step158", "stage1__final__step125"}


def test_dedupe_parse_versions_and_logs(tmp_path):
    a = Snapshot(tmp_path / "x", "r", "latest", 5)
    z = Snapshot(tmp_path / "z", "r", "latest", 9)
    assert dedupe([a, Snapshot(tmp_path / "y", "r", "latest", 5), z]) == [a, z]
    assert parse_versions("1-3,7,5-6,3") == [1, 2, 3, 5, 6, 7]
    root = fake_version(tmp_path / "v", {"stage1_full/latest": 3}, log_steps=3)
    (root / "stage1_full" / "plan.json").write_text('{"n_samples": 48, "optimizer_steps": 3}')
    (root / "stage2_e2rank" / "latest.old").mkdir(parents=True)                                       # the trainer's rotated backup
    for part in ("encoder", "reranker"):
        (root / "stage2_e2rank/latest.old" / part).mkdir()
        (root / "stage2_e2rank/latest.old" / part / "config.json").write_text("{}")
    (root / "stage2_e2rank/latest.old/train_state.json").write_text('{"step": 7}')
    assert all("latest.old" not in str(s.path) for s in find_snapshots(root))
    store = ResultsStore(tmp_path / "res")
    assert copy_logs(root, store, 4) == 1 and store.log_path("stage1_full", 4).exists()
    assert store.plan_path("stage1_full").exists()


def test_prepare_builds_and_stores_candidates_once_and_restricts_to_test_queries(tmp_path, monkeypatch):
    toy_beir(tmp_path / "data")
    store = ResultsStore(tmp_path / "res")
    D.REGISTRY["toy"] = D.EvalSet("toy", True, 30)
    try:
        p = D.prepare("toy", tmp_path / "data", store)
        assert sorted(p.queries) == ["q0", "q1", "q2", "q3"]                      # q4, q5 have no test judgments
        assert set(p.candidates) == set(p.queries) and all(len(v) <= 100 for v in p.candidates.values())
        top = p.candidates["q0"][0][0]
        assert top in p.texts and "red" in p.texts[top]                           # BM25 found a document containing the query word
        saved = read_trec_run(store.candidates_path("toy"))
        assert {q: [d for d, _ in v] for q, v in saved.items()} == {q: [d for d, _ in v] for q, v in p.candidates.items()}
        monkeypatch.setattr(D, "build_candidates", lambda *a, **k: (_ for _ in ()).throw(AssertionError("BM25 rebuilt")))
        assert D.prepare("toy", tmp_path / "data", store).candidates["q0"][0][0] == top      # candidates now come from the store
    finally:
        D.REGISTRY.pop("toy", None)


def test_unrunnable_and_unknown_datasets_fail_clearly(tmp_path):
    store = ResultsStore(tmp_path)
    with pytest.raises(KeyError, match="unknown dataset"):
        D.prepare("nope", tmp_path, store)
    with pytest.raises(FileNotFoundError, match="not downloadable"):
        D.prepare("signal1m", tmp_path, store)
    toy_beir(tmp_path / "data", name="dbpedia-entity")                              # data present but no candidates
    with pytest.raises(FileNotFoundError, match="Pyserini"):
        D.prepare("dbpedia-entity", tmp_path / "data", store)
    assert {n for n, e in D.REGISTRY.items() if e.runnable} >= set(D.PAPER_RUNNABLE)


def test_download_from_zip_and_unsafe_zip(tmp_path):
    make_zip(tmp_path / "toy.zip")
    assert (D.download_beir("toy", tmp_path / "data", zip_path=tmp_path / "toy.zip") / "corpus.jsonl").exists()
    with zipfile.ZipFile(tmp_path / "evil.zip", "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        D.safe_extract(tmp_path / "evil.zip", tmp_path / "out")


def test_entries_from_before_the_ranking_fix_count_as_missing(tmp_path):
    from rreval.store import ResultsStore
    s = ResultsStore(tmp_path)
    s.write_entry("a__latest__step5", "scifact", {"schema": 1, "snapshot": "a__latest__step5", "dataset": "scifact"})
    assert not s.has("a__latest__step5", "scifact")          # re-evaluated, not skipped
    assert list(s.entries()) == []                            # and never shown in a report
