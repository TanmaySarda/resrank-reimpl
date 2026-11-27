import os
import sys
import types

import pytest

from conftest import make_model
from helpers import fake_version, toy_beir
from rreval import datasets as D
from rreval import runner as R
from rreval.store import ResultsStore

QUIET = lambda m: None  # noqa: E731


@pytest.fixture
def prep(tmp_path):
    D.REGISTRY["toy"] = D.EvalSet("toy", True, 30)
    toy_beir(tmp_path / "data", "toy")
    store = ResultsStore(tmp_path / "res")
    yield store, {"toy": D.prepare("toy", tmp_path / "data", store)}
    D.REGISTRY.pop("toy", None)


def test_a_version_with_no_checkpoint_is_a_failure_that_is_retried_not_skipped(prep, tmp_path):
    store, prepared = prep
    state = {"layout": {}, "calls": 0}

    def download(v):
        state["calls"] += 1
        root = tmp_path / "dl"
        (root / "junk").mkdir(parents=True, exist_ok=True)
        (root / "junk" / "notes.txt").write_text("not a checkpoint")        # what a half-finished mount looks like
        return fake_version(root, state["layout"]) if state["layout"] else root

    args = (["toy"], store, prepared, download, lambda p: make_model().eval(), lambda r: None, R.EvalSettings())
    stats = R.collect([1], *args, log=QUIET)
    assert stats == {"versions_done": 0, "versions_skipped": 0, "versions_failed": 1}
    assert store.read_index(1) is None                                      # no empty index was recorded
    err = (tmp_path / "res/errors/v1.txt").read_text()
    assert "no complete checkpoint" in err and "junk/notes.txt" in err      # and the log says what was actually there
    state["layout"] = {"stage1": 125}                                       # the mount works next time
    assert R.collect([1], *args, log=QUIET)["versions_done"] == 1 and state["calls"] == 2
    assert store.has("stage1__final__step125", "toy")


def test_an_empty_index_left_by_older_code_is_retried(prep, tmp_path):
    store, prepared = prep
    store.write_index(7, [])                                                # what the old code wrote for an empty mount
    calls = []

    def download(v):
        calls.append(v)
        return fake_version(tmp_path / "dl7", {"stage1_full/latest": 40})

    stats = R.collect([7], ["toy"], store, prepared, download, lambda p: make_model().eval(), lambda r: None,
                      R.EvalSettings(), log=QUIET)
    assert calls == [7] and stats["versions_done"] == 1 and store.read_index(7)["snapshots"] == ["stage1_full__latest__step40"]


def test_downloader_forces_a_real_download_instead_of_a_notebook_mount(tmp_path, monkeypatch):
    seen = {}
    fake = types.ModuleType("kagglehub")

    def dataset_download(handle):
        seen.update(handle=handle, disable=os.environ.get("DISABLE_KAGGLE_CACHE"), cache=os.environ.get("KAGGLEHUB_CACHE"))
        return str(tmp_path / "somewhere")

    fake.dataset_download = dataset_download
    monkeypatch.setitem(sys.modules, "kagglehub", fake)
    monkeypatch.delenv("DISABLE_KAGGLE_CACHE", raising=False)
    download, cleanup = R.make_kaggle_downloader("me/ds", tmp_path / "cache", min_free_gb=0.001)
    assert str(download(5)) == str(tmp_path / "somewhere")
    assert seen == {"handle": "me/ds/versions/5", "disable": "1", "cache": str(tmp_path / "cache")}
    (tmp_path / "cache" / "x").mkdir(parents=True)
    cleanup(tmp_path)
    assert not (tmp_path / "cache").exists()
    with pytest.raises(RuntimeError, match="free in"):
        R.make_kaggle_downloader("me/ds", tmp_path / "cache2", min_free_gb=10**6)[0](1)
