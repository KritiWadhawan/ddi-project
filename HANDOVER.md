# Handover: experiments are done, analysis and write-up are next

Everything in Phases 1–3 (data, splits, baselines, model, training) is finished. This page
says what exists, what it means, what is still open, and — most importantly — **what the
results do not support**, so the write-up does not claim something this project's own
tables contradict.

Read [`README.md`](README.md) first for the numbers, then
[`results/protocol_collapse.md`](results/protocol_collapse.md) for the main result.

**Then go to [`PHASE_4_AND_5.md`](PHASE_4_AND_5.md)**, which is the working document for
what remains: the three analysis tasks with their exact commands and failure modes, the
section-by-section plan for the write-up, and the traps to warn an AI assistant about
before letting it touch the results CSVs.

## Before you can start: you need the checkpoints

`checkpoints/`, `results/logits/` and `data/` are **gitignored**, so cloning this repo does
not give you the trained models. They live in Google Drive at
`MyDrive/ddi_project_runs/checkpoints`. Ask for access — nothing that needs a model can be
reproduced without them.

Each run writes two files: `<run>.pt`, the selected epoch (6.3 MB), and `<run>_last.pt`,
rewritten every epoch so an interrupted Colab session can resume (19 MB — it carries
optimizer state as well as weights). **Only the `<run>.pt` files are needed for analysis.**
The folder also holds superseded round-1b runs, putting it over 600 MB in total, but the 15
runs behind the reported results come to about 95 MB of `<run>.pt` files, so copy just
those rather than the folder.

Verified present on 2026-11-23, all 15 with both files — the long suffix below is
`_L4_cwsqrt_do0.3_adamw_lr0.0005_wd0.01_fp`, which every reported run shares:

| checkpoint | what it backs |
|---|---|
| `S1_seed{0,1,2,3,4}_coattn…` | the S1 result, 5 seeds |
| `S2_seed{0,1,2,3,4}_coattn…` | the S2 result, 5 seeds |
| `transductive_seed0_coattn…` | the transductive result |
| `transductive_seed0_mean…`, `transductive_seed0_coattn_nointer…` | the matched-budget ablations |
| `S1_seed0_mean…`, `S1_seed0_coattn_nointer…` | the earlier S1 ablations |

Anything else in the folder is a superseded round-1b variant (recognisable by a `_de0.2`
or `_ma0.15` tag, or by a missing `cwsqrt`) and is not what the results tables report.
Re-check before planning around it:

```
!ls -la /content/drive/MyDrive/ddi_project_runs/checkpoints
```

What the repo *does* give you without any of that: every metric
([`results/gnn_metrics.csv`](results/gnn_metrics.csv), 94 rows), every per-epoch training
curve ([`results/runs/`](results/runs/), 52 logs), and the baselines, which refit from
scratch on CPU in about 20 minutes with `python src/baselines.py`.

`data/` rebuilds from the raw file in a few minutes — see **Reproducing** in the README.
It is checked against [`results/cleaning_log.json`](results/cleaning_log.json), so if the
rebuild silently differs you will be told.

## The result, in one table

Test `macro_f1_occurring`, selected model (4-layer encoder + Morgan fingerprint fusion,
sqrt class weights) vs the Morgan + Random Forest baseline:

| protocol | test pairs contain | seeds | GNN | RF | GNN keeps | RF keeps |
|---|---|---|---|---|---|---|
| transductive | both drugs usually seen | 1 | **0.950** | 0.808 | 100% | 100% |
| S2 | exactly one drug unseen | 5 | 0.585 ± 0.009 | **0.594 ± 0.013** | 61.5% | 73.5% |
| S1 | both drugs unseen | 5 | **0.314 ± 0.043** | 0.270 ± 0.043 | 33.0% | 33.4% |

The last two columns are the contribution. The GNN loses its advantage *faster than the
baseline does* at the first step away from the transductive protocol, so that advantage is
memorised drug identity rather than transferable chemistry. Transductive is the protocol
most DDI papers report.

## What the results do NOT support

Please check anything you write against this list.

1. **S1 is parity, not a win.** The +0.044 is against the RF *as trained*. The honest
   baseline is the RF with its own validation-tuned prior adjustment, which is a genuine
   gain for the RF and gave the GNN nothing
   ([`results/logit_adjustment.md`](results/logit_adjustment.md)). Against that bar, over
   five seeds: **RF 0.3150 ± 0.0272 vs GNN 0.3138 ± 0.0425.** The baseline is nominally
   ahead by 0.0012; the GNN wins 3 seeds of 5; the paired difference is −0.0012 against a
   paired sd of 0.0253. That is indistinguishable, so write "matches" and never "beats".
   Note also that the calibrated RF is the **more stable** of the two (sd 0.027 vs 0.043).
   Use the adjusted bar.
2. **The ablations are one seed, in the easiest regime.** Neither the co-attention pooling
   nor the bipartite cross-drug GATConv has a measurable effect on transductive (largest
   difference 0.0031 against a plateau sd of 0.0078). That is *not* "the architecture is
   useless" — it is "no effect we can resolve here". Settling it needs several seeds,
   most usefully on S2.
3. **Do not quote the `macro_f1` column.** It uses sklearn's default label set (classes in
   `y_true` **or** `y_pred`), so a model that declines to predict rare classes deletes its
   own zero-F1 entries and scores higher without classifying anything better. It is **not
   comparable between models**. It is kept only because the early screening tables are
   internally consistent in it. The primary metric is `macro_f1_occurring`.
4. **Attention case studies are dropped.** Co-attention has no measurable effect on
   performance, so presenting its weights as learned chemistry would be contradicted by our
   own ablation table. The replacement analysis is per-class F1 against training frequency
   (below).
5. **Transductive is one seed and is an upper bound**, documented as such in
   [`src/splits.py`](src/splits.py). Report it as a ceiling, not as a result.
6. **Selection is on validation, never test.** Every model and epoch in this project was
   chosen on validation; test was read once per run. Keep it that way.

## Still open

| item | what it is | cost |
|---|---|---|
| per-class F1 **regenerate, do not extend** | [`results/per_class_f1.csv`](results/per_class_f1.csv) holds S1 seeds 0–2 (258 rows), GNN only — and its rows are stale. It was written by `037f3ef` on 2026-11-17, *before* `ca75763` fixed checkpoint selection on 11-18; the reported five-seed runs came later still (`5b993b0`, 11-22). Proof: `predict()` is a plain `argmax` at τ = 0, so this file's per-seed means would have to equal the reported `macro_f1_all86` exactly, and they differ by −0.0146 / +0.0004 / −0.0008 — inconsistent in sign, so superseded checkpoints rather than a τ offset. Regenerate everything with `src/adjust.py --per-class --tau-min 0 --tau-max 0`, then extend to S2 and transductive. The RF half does not exist and needs ~20 lines. | GPU session + ~20 lines |
| prior adjustment on S2 / transductive | Neither model gets it there. Symmetric, so fair — but the RF gains from it on S1 (+0.045 over five seeds, 0.2697 → 0.3150), and a reviewer may ask why the baseline only got its best shot in one regime. `adjust.py` already handles any split; `adjust_rf.py` is hardcoded to S1, cache filename included. The τ-selection metric in both scripts was corrected on 2026-11-27 ([`results/logit_adjustment.md`](results/logit_adjustment.md)), so fresh runs are comparable to the current tables. | ~1 h code + CPU |
| literature comparison | No published method has been re-evaluated under S1/S2 here. If published work reports transductive DrugBank in the same 0.95 band and does not report cold-start, that is what turns this from a model paper into a protocol critique. Worth checking before writing the introduction. | reading, no compute |

## The analysis that replaces the case studies

Per-class F1 against each class's training frequency. The claim is that the GNN's
transductive advantage is memorisation, so the prediction is specific: its per-class edge
over the RF should track how often a class appears in training, and should flatten on S1
where neither model has seen the drugs. [`results/per_class_f1.csv`](results/per_class_f1.csv)
already has the right columns (`train_frac`, `test_support`, `f1`) — it just needs the
other regimes.

If that pattern holds it is direct evidence for the main claim. If it does not, the claim
needs weakening, and it is much better to find that now than after the paper is drafted.

## Things that will bite you

- **`--resume` skips any run whose name is already in `gnn_metrics.csv`**
  ([`src/train.py:140`](src/train.py)). To re-run something, move its rows to
  `gnn_metrics_superseded.csv` first. `--epochs` and `--patience` are *not* part of the run
  name, so changing them alone will not create a new run.
- **Best-epoch validation is a maximum over however many epochs a run survived.** On a
  noisy plateau that favours whichever run trained longest — worth ~0.01 here, and it
  silently produced a wrong ablation result once already. Variants meant to be compared
  must be trained to a fixed budget (`--epochs N --patience 999`).
- **The Colab notebook symlinks `results/runs` and `results/gnn_metrics.csv` into Drive.**
  Both are tracked by git, so the clone has a typechange on tracked paths. The repo-update
  cell handles this by hard-resetting rather than pulling; do not change it back to
  `git pull`.
- **Checkpoints are written every epoch to `<run>_last.pt`** so interrupted Colab sessions
  resume. Deleting it forces a retrain from scratch.
- **`adjust_rf.py` trusts its probability cache blindly.** `adjust.py` stamps each cached
  logit file with the checkpoint's size and mtime and recomputes when either changes
  ([`src/adjust.py:61`](src/adjust.py)); `adjust_rf.py` only checks `cache.exists()`
  ([`src/adjust_rf.py:38`](src/adjust_rf.py)). A bad cache is therefore used silently and
  for ever. This has already happened once: `results/logits/RF_S1_seed4.npz` scored 0.218830
  at tau = 0 where `baseline_metrics.csv` says 0.218417. Two fresh fits both returned
  0.218417 exactly, and `predict()` agreed with a manual `argmax`, so `fit_rf` is
  deterministic and the cache file simply was not produced by the current code. Regenerated
  2026-12-02. If an RF number ever disagrees with `baseline_metrics.csv` at tau = 0, delete
  the cache rather than looking for the bug in the model.

## Where things are

| path | contents |
|---|---|
| `results/gnn_metrics.csv` | every GNN run's best-epoch val/test metrics (94 rows) |
| `results/gnn_metrics_superseded.csv` | runs replaced by a later one, kept for inspection (10 rows) |
| `results/baseline_metrics.csv`, `baseline_summary.csv` | majority + RF, all three Macro-F1 variants |
| `results/adjusted_rf_metrics.csv` | the RF with validation-tuned prior adjustment (S1) |
| `results/per_class_f1.csv` | per-class F1 vs training frequency — **S1 seeds 0–2 only** |
| `results/runs/` | per-epoch training curves, 52 logs |
| `results/*.md` | the three write-ups: protocol collapse, prior adjustment, augmentation |
| `notebooks/gpu_train.ipynb` | Colab/Kaggle training; clones the repo, rebuilds data, runs the configured experiments |

Commit messages carry the reasoning behind each round, including two cases where a
reported number turned out to be an artifact of how it was measured. `git log` is worth
reading before trusting any single figure.
