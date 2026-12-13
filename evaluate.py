"""Cross-validated accuracy of the hybrid Naive Bayes model.

    python evaluate.py            # 5-fold on train_data.csv
    python evaluate.py --folds 10

test_data.csv has no labels, so honest accuracy has to come from holding out part of the training rows.
Folds are assigned by row position (row i goes to fold i % k), so the result is deterministic.
"""

import argparse
import csv
from pathlib import Path

from emotion_model import HybridNaiveBayes


def cross_validate(rows, target, folds=5):
    """Return (accuracy, per_class_recall) over `folds` deterministic folds."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    labelled = [row for row in rows if str(row.get(target, "")).strip()]
    if len(labelled) < folds:
        raise ValueError("not enough labelled rows for that many folds")
    correct = 0
    seen = {}
    hits = {}
    for fold in range(folds):
        train = [row for i, row in enumerate(labelled) if i % folds != fold]
        held_out = [row for i, row in enumerate(labelled) if i % folds == fold]
        model = HybridNaiveBayes(train, target)
        for row in held_out:
            truth = str(row[target]).strip()
            guess, _ = model.predict(row)
            seen[truth] = seen.get(truth, 0) + 1
            if guess == truth:
                correct += 1
                hits[truth] = hits.get(truth, 0) + 1
    recall = {label: hits.get(label, 0) / total for label, total in sorted(seen.items())}
    return correct / len(labelled), recall


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--csv", default=str(Path(__file__).with_name("train_data.csv")))
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for target in ("emotional_state", "intensity"):
        accuracy, recall = cross_validate(rows, target, args.folds)
        print(f"{target}: {accuracy:.1%} accuracy ({args.folds}-fold, {len(rows)} rows)")
        for label, value in recall.items():
            print(f"  {label:<12} recall {value:.1%}")


if __name__ == "__main__":
    main()
