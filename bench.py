"""How fast is the model? Reports training time and analyze() latency (standard library only).

    python bench.py            # 500 requests
    python bench.py --n 2000
"""

import argparse
import statistics
import time
from pathlib import Path

from emotion_model import EmotionModel

SAMPLES = [
    "I can't switch off and my mind keeps racing about tomorrow",
    "calm morning walk, feeling steady and ready to work",
    "so much to do and not enough time, everything feels heavy",
    "nothing special today, just an ordinary day",
]


def run(n=500, csv_path=None):
    """Returns a dict of timings in milliseconds. `n` analyze() calls cycle through a few sample entries."""
    csv_path = csv_path or Path(__file__).with_name("train_data.csv")
    start = time.perf_counter()
    model = EmotionModel(csv_path)
    train_ms = (time.perf_counter() - start) * 1000
    times = []
    for i in range(n):
        payload = {"journal_text": SAMPLES[i % len(SAMPLES)], "stress_level": 1 + i % 5}
        t = time.perf_counter()
        model.analyze(payload)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return {
        "rows": len(model.rows),
        "train_ms": round(train_ms, 1),
        "requests": n,
        "mean_ms": round(statistics.fmean(times), 3),
        "p50_ms": round(times[len(times) // 2], 3),
        "p95_ms": round(times[int(len(times) * 0.95) - 1], 3),
        "per_second": round(n / (sum(times) / 1000)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()
    result = run(args.n)
    for key, value in result.items():
        print(f"{key:>12}: {value}")


if __name__ == "__main__":
    main()
