# resrank_eval: evaluate every saved checkpoint

Separate from the training code. It evaluates each snapshot in a Kaggle dataset of checkpoints on BEIR datasets and keeps the
numbers in a results dataset, so nothing is ever evaluated twice.

## How it works
- A version of the checkpoints dataset is downloaded with `kagglehub` (one at a time, deleted afterwards), every complete
  snapshot in it is found (`encoder/`, `reranker/`, `train_state.json`; the same snapshot appearing in several versions is
  evaluated once), reranked on each dataset, and one JSON file per (snapshot, dataset) is written.
- A version whose snapshots already have results for all requested datasets is skipped **without downloading**.
- With two GPUs, two processes each take every second version. A publisher uploads the results folder every 10 minutes.
- Candidates are BM25 top-100 lists, built once and stored (`candidates/`), so all snapshots are reranked from identical lists.
  Evaluation settings (passage length 256, query length 128, fp16, original BM25 order) match the training-time evaluations.

## Results layout (the results dataset)
    entries/<run>__<latest|final>__step<N>/<dataset>.json    nDCG@10, per-query nDCG, version, step, settings
    entries/bm25__baseline__step0/...   entries/untrained__baseline__step0/...
    candidates/<dataset>.bm25.run       index/v<N>.json       logs/<run>/v<N>.jsonl       errors/v<N>.txt
    retrieval/<snapshot>/<dataset>.json             the retrieval comparison (below): per-query numbers of every list
    retrieval/<snapshot>/<dataset>.<list>.run.gz    dense and hybrid candidates, the three reranked lists

Read them any time without a GPU: attach the dataset and run `python -m rreval report`, or load the JSON files directly.

## The report (`python -m rreval report --chain stage1_full stage2_e2rank`)
Stage 2 steps continue after stage 1 steps on one x-axis: a run in the chain starts at the newest snapshot of the run before it
(the checkpoint the next stage was initialised from). Runs outside the chain (e.g. the early 2,000-sample `stage1` run) are
tabulated and drawn, but not linked.

| file | content |
|---|---|
| `ndcg_and_loss_vs_step.png` | one graph: nDCG@10 of every dataset and their mean (dotted: BM25), plus the three training losses (grey), stage 1 then stage 2 |
| `ndcg_vs_step.png` | one panel per dataset with the bootstrap interval, baselines and the stage boundary |
| `ndcg_vs_loss.png` | one row per run, one column per loss (total, infonce, ranknet): nDCG against smoothed loss |
| `snapshot_table.csv` | per snapshot: step, shared-axis step, samples seen (from `plan.json`), the three smoothed losses, nDCG per dataset |
| `improvement.csv/.json` | each stage's newest snapshot vs its start (stage 1: untrained), vs BM25, vs untrained: difference, 95% interval, P(better), queries won/lost/tied |
| `consecutive.csv` | each snapshot vs the one before it (including stage 1 end -> first stage 2 snapshot) with a verdict |
| `correlation.json` | per run and per loss: Spearman rho with permutation p and interval, partial rho given the step, rho of consecutive changes, second half, sensitivity to the loss window (25/50/100), per-dataset rho, how far the lowest-loss snapshot is from the best; `gains`: best step and plateau |
| `results_long.csv`, `summary_wide.csv` | one row per (snapshot, dataset) with intervals; one row per snapshot |

How to read them: all intervals and verdicts are paired by query and cover the choice of test queries only (there is one
training run per stage). A correlation between loss and nDCG across snapshots is partly produced by time alone (both trend with
the step), so look at the partial and delta columns before believing it. The plateau is the earliest snapshot after which no later
one is clearly better, with no correction for the many comparisons.

## Datasets
Run by default: `scifact nfcorpus trec-covid webis-touche2020` (the paper's four that can be run here). Optional, not in the
paper: `arguana scidocs fiqa` (cheap to add; fiqa encodes many documents per snapshot). **Not run:** `signal1m`, `trec-news`,
`robust04` (not publicly downloadable); `dbpedia-entity`, `trec-dl-2019`, `trec-dl-2020` (BM25 over millions of passages is
beyond the built-in BM25: put a BM25 top-100 run from an external index at `candidates/<name>.bm25.run` in the results folder
and they are evaluated like the others, given the dataset files are present).

## Commands (`python -m rreval ...`)
`prepare`, `baselines`, `run`, `status`, `publish`, `report`, `retrieval`, `retrieval-report`. See the notebook
`notebooks/eval_all_versions.ipynb`.

## Retrieval comparison (the paper's Table III): `retrieval` and `retrieval-report`
For a few chosen models (checkpoint folders or `handle@version`), each reranks the top-100 from three first stages:
BM25 (the stored candidates), Dense (the model's own encoder over the whole corpus, cosine) and Dense + BM25 (RRF,
K = 60), each fed in its retriever's order. One job = one (model, dataset): the corpus is encoded once and those
embeddings serve the dense search and all three reranks, so the BM25 row equals the version evaluation's number for
that snapshot. Workers (one per GPU) claim jobs with lock directories; finished jobs, and finished downloaded models,
are skipped. `retrieval-report` writes `first_stage`, `reranked`, `reranked_rrf_bm25` and `tests` (paired bootstrap
per dataset and averaged) as CSV and markdown. Notebook cells 11 to 14.

## Notes
- `rreval/core/` is a copy of the model code from the training project (`schemas.py`, `io_utils.py`, `model/{encoder,fusion,
  losses,pooling,prompts,reranker,resrank,scoring,sequence}.py`; imports renamed from `resrank.` to `rreval.core.`), so this
  project does not depend on it. If the model architecture or its defaults ever change, copy the new files in.
- `latest.old` folders (the trainer's rotated backup of `latest`) are ignored when looking for snapshots.
- Downloading versions with `kagglehub.dataset_download("<owner>/<dataset>/versions/<N>")` is kagglehub's documented format
  but has not been tested against your dataset yet. Failures are written to `errors/v<N>.txt` and retried on the next run.
- The loss-vs-nDCG correlation is reported with a permutation p-value and the second half of each run separately; a flat
  training loss with flat nDCG gives no correlation to show.
