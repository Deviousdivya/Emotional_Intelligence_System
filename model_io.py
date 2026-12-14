"""Save and load a trained HybridNaiveBayes as plain JSON (no pickle, so a file can never run code when loaded).

Training reads the CSV and counts words; loading a saved model skips that, which matters when the training set grows.
    python model_io.py save model.json
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from emotion_model import CATEGORY_FEATURES, NUMERIC_FEATURES, HybridNaiveBayes

FORMAT_VERSION = 1


def to_dict(model):
    return {
        "format": FORMAT_VERSION,
        "target": model.target,
        "alpha": model.alpha,
        "classes": model.classes,
        "total_rows": model.total_rows,
        "class_counts": dict(model.class_counts),
        "text_counts": {label: dict(counts) for label, counts in model.text_counts.items()},
        "text_totals": dict(model.text_totals),
        "category_counts": {
            feature: {label: dict(counts) for label, counts in by_label.items()}
            for feature, by_label in model.category_counts.items()
        },
        "category_values": {feature: sorted(values) for feature, values in model.category_values.items()},
        "numeric_stats": {
            feature: {label: list(stats) for label, stats in by_label.items()}
            for feature, by_label in model.numeric_stats.items()
        },
        "vocabulary": sorted(model.vocabulary),
    }


def from_dict(data):
    if not isinstance(data, dict) or data.get("format") != FORMAT_VERSION:
        raise ValueError("Unsupported model file.")
    model = HybridNaiveBayes([], data["target"], alpha=data["alpha"])
    model.classes = list(data["classes"])
    model.total_rows = data["total_rows"]
    model.class_counts = Counter(data["class_counts"])
    model.text_counts = defaultdict(Counter, {label: Counter(c) for label, c in data["text_counts"].items()})
    model.text_totals = Counter(data["text_totals"])
    model.category_counts = {
        feature: defaultdict(Counter, {label: Counter(c) for label, c in data["category_counts"].get(feature, {}).items()})
        for feature in CATEGORY_FEATURES
    }
    model.category_values = {feature: set(data["category_values"].get(feature, [])) for feature in CATEGORY_FEATURES}
    model.numeric_stats = {
        feature: {label: tuple(stats) for label, stats in data["numeric_stats"].get(feature, {}).items()}
        for feature in NUMERIC_FEATURES
    }
    model.vocabulary = set(data["vocabulary"])
    return model


def save(model, path):
    Path(path).write_text(json.dumps(to_dict(model), ensure_ascii=False), encoding="utf-8")


def load(path):
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "save":
        sys.exit("usage: python model_io.py save model.json")
    from emotion_model import EmotionModel

    trained = EmotionModel(Path(__file__).with_name("train_data.csv")).state_model
    save(trained, sys.argv[2])
    print(f"saved {trained.total_rows} rows, {len(trained.vocabulary)} words to {sys.argv[2]}")
