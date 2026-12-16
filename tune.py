"""Pick the smoothing constant `alpha` by cross-validation.

    python tune.py                 # tries 0.1 ... 2.0 for both models
    python tune.py --folds 3

Naive Bayes adds `alpha` to every word and category count. Too small overfits rare words; too large washes out the
signal. The shipped default is 0.8; this reports whether another value scores better.
"""

import argparse
import csv
from pathlib import Path

from emotion_model import HybridNaiveBayes

GRID = (0.1, 0.3, 0.5, 0.8, 1.2, 2.0)


def accuracy(rows, target, alpha, folds=5):
    labelled = [row for row in rows if str(row.get(target, "")).strip()]
    if folds < 2 or len(labelled) < folds:
        raise ValueError("need at least 2 folds and as many labelled rows as folds")
    correct = 0
    for fold in range(folds):
        model = HybridNaiveBayes([r for i, r in enumerate(labelled) if i % folds != fold], target, alpha=alpha)
        correct += sum(model.predict(r)[0] == str(r[target]).strip() for i, r in enumerate(labelled) if i % folds == fold)
    return correct / len(labelled)


def tune(rows, target, folds=5, grid=GRID):
    """Returns (best_alpha, {alpha: accuracy}); ties go to the smaller alpha."""
    scores = {alpha: accuracy(rows, target, alpha, folds) for alpha in grid}
    best = max(scores, key=lambda a: (scores[a], -a))
    return best, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    with open(Path(__file__).with_name("train_data.csv"), encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for target in ("emotional_state", "intensity"):
        best, scores = tune(rows, target, args.folds)
        print(f"{target}: best alpha {best}")
        for alpha, value in scores.items():
            print(f"  alpha {alpha:<4} accuracy {value:.1%}")


if __name__ == "__main__":
    main()
