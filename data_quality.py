"""A health check for the training CSV, so a bad edit is caught before it quietly changes the model.

    python data_quality.py              # checks train_data.csv, exits 1 if there are errors
"""

import csv
from pathlib import Path
import sys

REQUIRED = ("journal_text", "emotional_state", "intensity")
NUMERIC_RANGES = {"sleep_hours": (0, 24), "energy_level": (1, 5), "stress_level": (1, 5), "duration_min": (0, 240)}


def check(rows):
    """Returns (errors, warnings) as lists of strings."""
    errors, warnings = [], []
    if not rows:
        return ["the file has no rows"], warnings
    for column in REQUIRED:
        if column not in rows[0]:
            errors.append(f"missing column: {column}")
    if errors:
        return errors, warnings

    seen, duplicates = set(), 0
    states, intensities = {}, {}
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        text = (row.get("journal_text") or "").strip()
        state = (row.get("emotional_state") or "").strip()
        intensity = (row.get("intensity") or "").strip()
        if not text:
            errors.append(f"line {line}: empty journal_text")
        if not state:
            errors.append(f"line {line}: empty emotional_state")
        if intensity not in {"1", "2", "3", "4", "5"}:
            errors.append(f"line {line}: intensity {intensity!r} is not 1 to 5")
        for column, (low, high) in NUMERIC_RANGES.items():
            raw = row.get(column)
            if raw in (None, ""):
                continue
            try:
                value = float(raw)
            except ValueError:
                errors.append(f"line {line}: {column} {raw!r} is not a number")
                continue
            if not low <= value <= high:
                warnings.append(f"line {line}: {column} {value:g} outside {low}-{high}")
        key = (text.lower(), state, intensity)
        if key in seen:
            duplicates += 1
        seen.add(key)
        states[state] = states.get(state, 0) + 1
        intensities[intensity] = intensities.get(intensity, 0) + 1

    if duplicates:
        warnings.append(f"{duplicates} duplicate row(s)")
    if len(states) > 1:
        ratio = max(states.values()) / min(states.values())
        if ratio > 3:
            warnings.append(f"emotional_state is imbalanced ({ratio:.1f}x between the largest and smallest class)")
    return errors, warnings


def main(path=None):
    path = Path(path or Path(__file__).with_name("train_data.csv"))
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    errors, warnings = check(rows)
    for message in errors:
        print("error:", message)
    for message in warnings:
        print("warning:", message)
    print(f"{len(rows)} rows, {len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
