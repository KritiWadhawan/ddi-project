"""Per-class F1 for the unadjusted (tau=0) RF+Morgan baseline, all protocols.

Writes one part file per run under results/rf_parts/ (so an interrupted run resumes),
then results/per_class_f1_rf.csv. Does not touch adjusted_rf_metrics.csv.

    python src/rf_per_class.py
"""
import csv
import gc
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from baselines import CLASSES_1BASED, _to_features, scores
from features import build_fp_table
from splits import SEEDS, load_data, make_split

ROOT = Path(__file__).resolve().parent.parent
PARTS = ROOT / "results" / "rf_parts"
LOGITS = ROOT / "results" / "logits"
OUT = ROOT / "results" / "per_class_f1_rf.csv"
FIELDS = ["model", "split", "seed", "class", "train_frac", "test_support", "f1"]


def forest_proba(train, splits, fp_table, n_trees=200, step=10, size=5000):
    """Mean predict_proba of the same forest as baselines.fit_rf, built in groups.

    warm_start skips len(estimators_) seeds before drawing new ones, so replacing
    used trees with None frees memory while keeping each tree's seed unchanged.
    """
    X, y = _to_features(train, fp_table), train.Y.values
    clf = RandomForestClassifier(n_estimators=0, warm_start=True, n_jobs=-1,
                                 random_state=0, class_weight="balanced_subsample")
    total = [np.zeros((len(sp), len(np.unique(y)))) for sp in splits]
    done = 0
    while done < n_trees:
        clf.n_estimators = min(done + step, n_trees)
        clf.fit(X, y)
        for tot, sp in zip(total, splits):
            for i in range(0, len(sp), size):
                Z = _to_features(sp.iloc[i:i + size], fp_table).astype(np.float32)
                for tree in clf.estimators_[done:]:
                    tot[i:i + size] += tree.predict_proba(Z, check_input=False)
        for j in range(done, len(clf.estimators_)):
            clf.estimators_[j] = None
        done = clf.n_estimators
        gc.collect()
        if done % 50 == 0:
            print(f"  {done}/{n_trees} trees", flush=True)
    return clf.classes_, [t / n_trees for t in total]


def reference():
    with open(ROOT / "results" / "baseline_metrics.csv") as f:
        return {(r["split"], int(r["seed"])): float(r["macro_f1_occurring"])
                for r in csv.DictReader(f) if r["model"] == "RF+Morgan" and r["set"] == "test"}


def main():
    PARTS.mkdir(parents=True, exist_ok=True)
    df, fp_table, ref = load_data(), build_fp_table(), reference()
    runs = sorted(((n, s) for n, ss in SEEDS.items() for s in ss),
                  key=lambda r: (r[0] == "transductive", r[1], r[0]))
    for name, seed in runs:
        part = PARTS / f"{name}_seed{seed}.csv"
        if part.exists():
            continue
        train, val, test = make_split(name, df, seed)
        print(f"{name} seed {seed}: fitting on {len(train)} pairs", flush=True)
        classes, (p_val, p_test) = forest_proba(train, [val, test], fp_table)
        y, pred = test.Y.values, classes[p_test.argmax(1)]
        # Keep the probabilities so the tau sweep (Task 2) needs no refit.
        LOGITS.mkdir(parents=True, exist_ok=True)
        counts = np.bincount(train.Y.values - 1, minlength=86).astype(float)
        data = {"prior": counts / counts.sum(), "meta": np.array([name, seed, 0], dtype=object)}
        for tag, sp, p in [("val", val, p_val), ("test", test, p_test)]:
            full = np.zeros((len(sp), 86))
            full[:, classes - 1] = p
            data[f"{tag}_logits"] = np.log(np.clip(full, 1e-12, None))
            data[f"{tag}_y"] = sp.Y.values - 1
        np.savez_compressed(LOGITS / f"RF_{name}_seed{seed}.npz", **data)
        got = scores(y, pred, CLASSES_1BASED)["macro_f1_occurring"]
        print(f"RESULT {name} seed {seed}: test {got:.4f}  saved {ref[(name, seed)]:.4f}"
              f"  diff {got - ref[(name, seed)]:+.5f}", flush=True)
        f1s = f1_score(y, pred, average=None, labels=CLASSES_1BASED, zero_division=0)
        support = np.bincount(y, minlength=87)[1:]
        frac = np.bincount(train.Y.values, minlength=87)[1:] / len(train)
        with open(part, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for c in range(86):
                w.writerow(dict(zip(FIELDS, ["RF+Morgan", name, seed, c + 1, frac[c],
                                             int(support[c]), f1s[c]])))
    rows = []
    for name, seed in runs:
        with open(PARTS / f"{name}_seed{seed}.csv") as f:
            rows += list(csv.DictReader(f))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"DONE wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
