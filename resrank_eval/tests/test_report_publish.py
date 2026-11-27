import json
from pathlib import Path

import pytest

from rreval import publish as P
from rreval import report as RP
from rreval.store import ResultsStore


def put(store, sid, run, kind, step, ds, per_query, version=1):
    store.write_entry(sid, ds, {"schema": 2, "snapshot": sid, "run": run, "kind": kind, "step": step, "version": version, "dataset": ds,
                                "ndcg10": sum(per_query) / len(per_query), "n_queries": len(per_query),
                                "per_query": {f"q{i}": v for i, v in enumerate(per_query)}})


def fill(store, steps, ndcg_of, loss_of, datasets=("scifact", "nfcorpus"), run="r", version=9, n_q=3):
    for s in steps:
        for ds in datasets:
            base = ndcg_of(s) + (0.0 if ds == "scifact" else -0.3)
            put(store, f"{run}__latest__step{s}", run, "latest", s, ds, [base + 0.01 * ((q % 3) - 1) for q in range(n_q)], version=version)
    log = store.root / f"logs/{run}/v{version}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join(json.dumps({"step": s, "total": loss_of(s), "infonce": 2 * loss_of(s), "ranknet": 0.9 * loss_of(s)})
                             for s in range(1, max(steps) + 1)))


def test_statistics_helpers():
    assert RP.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert RP.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert RP.spearman([1, 2, 3], [5, 5, 5]) is None and RP.spearman([1, 2], [1, 2]) is None
    assert RP.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486, abs=1e-3)            # ties use average ranks
    assert RP.permutation_p(list(range(12)), list(range(12))) < 0.01
    assert RP.permutation_p(list(range(12)), [3, 9, 1, 7, 2, 11, 0, 8, 4, 10, 5, 6]) > 0.1
    m, lo, hi = RP.mean_ci([0.2, 0.4, 0.6, 0.8] * 25)
    assert lo < m < hi and m == pytest.approx(0.5)
    recs = [{"step": 1, "total": 9.0}, {"step": 2, "total": 8.0}, {"step": 3, "total": 7.0}, {"step": 2, "total": 1.0}]
    assert RP.smoothed_loss(recs, 3, window=2) == pytest.approx((1.0 + 7.0) / 2)                   # the replayed step 2 (later record) wins
    assert RP.smoothed_loss(recs, 0) is None and RP.start_loss(recs, first=2) == pytest.approx(5.0)


def test_report_finds_the_correlation_when_it_exists_and_not_when_it_does_not(tmp_path):
    steps = list(range(100, 1100, 100))
    s1 = ResultsStore(tmp_path / "a")
    fill(s1, steps, lambda s: 0.3 + s / 5000, lambda s: 2.0 - s / 1000)                          # ndcg up as loss falls
    r = RP.make_report(s1, tmp_path / "out_a", window=10, n_boot=100)
    info = r["correlation"]["runs"]["r"]
    assert info["n_snapshots"] == 10 and info["spearman"] == pytest.approx(-1.0) and info["p_value"] < 0.01
    assert r["datasets"] == ["nfcorpus", "scifact"]
    s2 = ResultsStore(tmp_path / "b")                                                             # loss falls steadily, ndcg alternates
    fill(s2, steps, lambda s: 0.5 if (s // 100) % 2 else 0.6, lambda s: 2.0 - s / 1000)
    info2 = RP.make_report(s2, tmp_path / "out_b", window=10, n_boot=100)["correlation"]["runs"]["r"]
    assert abs(info2["spearman"]) < 0.3 and info2["p_value"] > 0.2                                # no claim of correlation here


def test_report_files_and_baselines(tmp_path):
    store = ResultsStore(tmp_path / "res")
    fill(store, [50, 100, 150, 200], lambda s: 0.4 + s / 1000, lambda s: 1.5 - s / 400)
    for ds, v in (("scifact", 0.66), ("nfcorpus", 0.31)):
        put(store, "bm25__baseline__step0", "bm25", "baseline", 0, ds, [v, v, v], version=0)
        put(store, "untrained__baseline__step0", "untrained", "baseline", 0, ds, [0.04, 0.04, 0.04], version=0)
    out = tmp_path / "report"
    r = RP.make_report(store, out, window=5, n_boot=50)
    for f in ("results_long.csv", "summary_wide.csv", "correlation.json"):
        assert (out / f).stat().st_size > 0
    wide = (out / "summary_wide.csv").read_text().splitlines()
    assert wide[0].startswith("snapshot,run,kind,step,version") and any(l.startswith("bm25__baseline__step0") for l in wide)
    pytest.importorskip("matplotlib")
    assert set(r["files"]) == {"ndcg_vs_step.png", "ndcg_vs_loss.png", "ndcg_and_loss_vs_step.png"} and (out / "ndcg_vs_step.png").stat().st_size > 5000
    for f in ("snapshot_table.csv", "improvement.csv", "improvement.json", "consecutive.csv"):
        assert (out / f).exists()
    with pytest.raises(FileNotFoundError):
        RP.make_report(ResultsStore(tmp_path / "empty"), tmp_path / "o")


def test_stage_results_skips_partial_files_and_upload_passes_the_whole_tree(tmp_path):
    res = tmp_path / "res"
    (res / "entries/a").mkdir(parents=True)
    (res / "entries/a/scifact.json").write_text("{}")
    (res / "entries/a/nfcorpus.json.tmp").write_text("half")
    (res / "candidates").mkdir()
    (res / "candidates/scifact.bm25.run").write_text("x")
    seen = []
    n = P.upload_results("me/ds", res, "n", uploader=lambda h, f, version_notes="": seen.append(
        sorted(str(p.relative_to(f)) for p in Path(f).rglob("*") if p.is_file())))
    assert n == 2 and seen == [["candidates/scifact.bm25.run", "entries/a/scifact.json"]]
    assert not (tmp_path / "_upload_results").exists()
    with pytest.raises(ValueError):
        P.upload_results("no-slash", res, uploader=lambda *a, **k: None)


def test_watch_uploads_on_change_retries_failures_and_does_a_final_upload(tmp_path):
    res, stop = tmp_path / "res", tmp_path / "STOP"
    calls, log, state = [], [], {"tick": 0, "fail": True}

    def uploader(handle, folder, version_notes=""):
        if state["fail"]:
            state["fail"] = False
            raise ConnectionError("down")
        calls.append(version_notes)

    def add(name):
        (res / "entries" / name).mkdir(parents=True)
        (res / "entries" / name / "x.json").write_text("{}")

    def sleep(_):
        state["tick"] += 1
        if state["tick"] == 2:
            add("b")                                                     # a new entry between two checks
        if state["tick"] == 4:
            add("c")                                                     # and one more right as the run ends
            stop.write_text("")

    add("a")
    n = P.watch("me/ds", res, 1, stop, uploader=uploader, log=log.append, sleep=sleep)
    assert any("WARNING" in m for m in log)                              # the first upload failed and was retried
    assert calls == ["1 entries", "2 entries", "3 entries"] and n == 3   # the entry added at the very end was uploaded


def fill_two_stages(store, n_q=20):
    """stage1_full steps 100..600 and stage2_e2rank steps 50..300 (stage 2 starts from stage 1's step 600)."""
    fill(store, range(100, 700, 100), lambda s: 0.30 + s / 3000, lambda s: 2.0 - s / 1000, datasets=("scifact", "nfcorpus"), run="stage1_full", version=3, n_q=n_q)
    fill(store, range(50, 350, 50), lambda s: 0.50 + s / 1500, lambda s: 1.2 - s / 1000, datasets=("scifact", "nfcorpus"), run="stage2_e2rank", version=20, n_q=n_q)
    for ds, v in (("scifact", 0.40), ("nfcorpus", 0.10)):
        put(store, "bm25__baseline__step0", "bm25", "baseline", 0, ds, [v] * n_q, version=0)
        put(store, "untrained__baseline__step0", "untrained", "baseline", 0, ds, [0.05] * n_q, version=0)
    store.plan_path("stage1_full").write_text(json.dumps({"n_samples": 9600, "optimizer_steps": 600}))


def test_stage_two_continues_the_x_axis_and_reports_all_three_losses(tmp_path):
    store = ResultsStore(tmp_path / "res")
    fill_two_stages(store)
    out = tmp_path / "rep"
    r = RP.make_report(store, out, window=10, n_boot=100)
    assert r["chain"] == ["stage1_full", "stage2_e2rank"] and r["offsets"] == {"stage1_full": 0, "stage2_e2rank": 600}
    rows = list(__import__("csv").DictReader(open(out / "snapshot_table.csv")))
    gs = {(x["run"], x["step"]): int(x["global_step"]) for x in rows}
    assert gs[("stage1_full", "600")] == 600 and gs[("stage2_e2rank", "50")] == 650 and gs[("stage2_e2rank", "300")] == 900
    first = next(x for x in rows if x["run"] == "stage1_full" and x["step"] == "100")
    assert first["samples"] == "1600" and float(first["loss_ranknet"]) == pytest.approx(0.9 * 1.9 - 0.9 * 0.0, abs=0.1) and first["loss_infonce"] and first["loss_total"]
    for run in ("stage1_full", "stage2_e2rank"):
        by = r["correlation"]["runs"][run]["by_loss"]
        assert set(by) == {"total", "infonce", "ranknet"} and all(by[k]["spearman"] == pytest.approx(-1.0) for k in by)
        assert by["total"]["min_loss_pick"]["regret"] == pytest.approx(0.0)
        assert by["total"]["partial_spearman_given_step"] is None or isinstance(by["total"]["partial_spearman_given_step"], float)
    assert "ndcg_and_loss_vs_step.png" in r["files"] and (out / "ndcg_and_loss_vs_step.png").stat().st_size > 5000
    assert "stage1_full" in RP.format_summary(r) and "Plateau" in RP.format_summary(r)


def test_improvement_table_compares_each_stage_with_its_start_bm25_and_untrained(tmp_path):
    store = ResultsStore(tmp_path / "res")
    fill_two_stages(store)
    r = RP.make_report(store, tmp_path / "rep", window=10, n_boot=200)
    imp = r["improvement"]
    assert {x["comparison"] for x in imp} == {"stage1_full: end vs start", "stage1_full: end vs BM25", "stage2_e2rank: end vs start",
                                              "stage2_e2rank: end vs BM25", "stage2_e2rank: end vs untrained"}
    s2 = {x["dataset"]: x for x in imp if x["comparison"] == "stage2_e2rank: end vs start"}
    assert set(s2) == {"scifact", "nfcorpus", "macro_mean"}
    assert s2["scifact"]["a"] == "stage2_e2rank__latest__step300" and s2["scifact"]["b"] == "stage1_full__latest__step600"   # start = end of stage 1
    gain = (0.50 + 300 / 1500) - (0.30 + 600 / 3000)                                                              # 0.7 - 0.5
    assert s2["scifact"]["diff"] == pytest.approx(gain, abs=1e-4) and s2["scifact"]["verdict"] == "better"
    assert s2["scifact"]["wins"] == 20 and s2["scifact"]["losses"] == 0 and s2["macro_mean"]["diff"] == pytest.approx(gain, abs=1e-4)
    cons = list(__import__("csv").DictReader(open(tmp_path / "rep" / "consecutive.csv")))
    assert any(c["boundary"] == "True" and c["from_gstep"] == "600" and c["to_gstep"] == "650" for c in cons)   # stage 1 end -> stage 2 first snapshot


def test_a_difference_inside_the_noise_is_not_called_better_and_the_plateau_is_found(tmp_path):
    store = ResultsStore(tmp_path / "res")
    steps = list(range(100, 1100, 100))
    fill(store, steps, lambda s: 0.3 + min(s, 500) / 1000, lambda s: 2.0 - s / 1000, run="r", n_q=30)          # rises until step 500, then flat
    g = RP.make_report(store, tmp_path / "rep", window=10, n_boot=200)["correlation"]["gains"]["r"]
    assert g["plateau_step"] == 500 and g["best_mean"] == pytest.approx(g["last_mean"])
    store2 = ResultsStore(tmp_path / "res2")                                                                  # two snapshots with opposite per-query changes
    put(store2, "r__latest__step1", "r", "latest", 1, "scifact", [0.5, 0.6, 0.4, 0.7, 0.3, 0.5])
    put(store2, "r__latest__step2", "r", "latest", 2, "scifact", [0.6, 0.5, 0.5, 0.6, 0.4, 0.4])
    c = RP.make_report(store2, tmp_path / "rep2", n_boot=200)
    assert c["offsets"] == {"r": 0}
    row = next(x for x in __import__("csv").DictReader(open(tmp_path / "rep2" / "consecutive.csv")) if x["dataset"] == "scifact")
    assert row["verdict"] == "no clear difference" and float(row["ci_low"]) < 0 < float(row["ci_high"])
