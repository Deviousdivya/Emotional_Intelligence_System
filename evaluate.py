"""Cross-validated accuracy of the hybrid Naive Bayes model.

    python evaluate.py            # 5-fold on train_data.csv
    python evaluate.py --folds 10

test_data.csv has no labels, so honest accuracy has to come from holding out part of the training rows.
Folds are assigned by row position (row i goes to fold i % k), so the result is deterministic.
"""

import argparse
import csv
import math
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


def confusion_and_brier(rows, target, folds=5):
    """Cross-validated confusion matrix and Brier score.

    Returns (matrix, brier): matrix[truth][guess] is a count; brier is the mean squared error of the predicted
    probabilities (0 is perfect; always guessing the uniform distribution scores (K-1)/K for K classes).
    """
    if folds < 2:
        raise ValueError("folds must be at least 2")
    labelled = [row for row in rows if str(row.get(target, "")).strip()]
    matrix = {}
    total = 0.0
    for fold in range(folds):
        model = HybridNaiveBayes([r for i, r in enumerate(labelled) if i % folds != fold], target)
        for row in (r for i, r in enumerate(labelled) if i % folds == fold):
            truth = str(row[target]).strip()
            guess, probabilities = model.predict(row)
            matrix.setdefault(truth, {}).setdefault(guess, 0)
            matrix[truth][guess] += 1
            total += sum((p - (1.0 if label == truth else 0.0)) ** 2 for label, p in probabilities.items())
    return matrix, total / len(labelled)


def log_loss(rows, target, temperature=1.0, folds=5):
    """Cross-validated log loss (lower is better) at a given temperature."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    labelled = [row for row in rows if str(row.get(target, "")).strip()]
    total = 0.0
    for fold in range(folds):
        model = HybridNaiveBayes([r for i, r in enumerate(labelled) if i % folds != fold], target)
        for row in (r for i, r in enumerate(labelled) if i % folds == fold):
            probabilities = model.predict_proba(row, temperature)
            total -= math.log(max(probabilities.get(str(row[target]).strip(), 0.0), 1e-12))
    return total / len(labelled)


def fit_temperature(rows, target, folds=5, grid=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)):
    """The temperature from `grid` with the lowest cross-validated log loss, and that loss."""
    best = min(((log_loss(rows, target, t, folds), t) for t in grid))
    return best[1], best[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--temperature", action="store_true", help="also find the temperature that calibrates the probabilities best")
    parser.add_argument("--matrix", action="store_true", help="also print the confusion matrix")
    parser.add_argument("--csv", default=str(Path(__file__).with_name("train_data.csv")))
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for target in ("emotional_state", "intensity"):
        accuracy, recall = cross_validate(rows, target, args.folds)
        print(f"{target}: {accuracy:.1%} accuracy ({args.folds}-fold, {len(rows)} rows)")
        for label, value in recall.items():
            print(f"  {label:<12} recall {value:.1%}")
        if args.temperature:
            best, loss = fit_temperature(rows, target, args.folds)
            print(f"  best temperature {best} (log loss {loss:.3f}; at 1.0 it is {log_loss(rows, target, 1.0, args.folds):.3f})")
        matrix, brier = confusion_and_brier(rows, target, args.folds)
        print(f"  Brier score {brier:.3f}")
        if args.matrix:
            labels = sorted(matrix)
            print("  confusion (rows = truth, columns = guess): " + " ".join(f"{l[:6]:>6}" for l in labels))
            for truth in labels:
                print(f"  {truth[:12]:<12} " + " ".join(f"{matrix[truth].get(g, 0):>6}" for g in labels))


if __name__ == "__main__":
    main()
