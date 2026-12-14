"""Summarise a run of check-ins (oldest first) into a few numbers a person can act on. Stateless: the caller keeps the history."""

from collections import Counter

MAX_ENTRIES = 60
HIGH_INTENSITY = 4


def _slope(values):
    """Least-squares slope per step (0 if fewer than two points)."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2
    mean_y = sum(values) / n
    num = sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values))
    den = sum((i - mean_x) ** 2 for i in range(n))
    return num / den


def summarize(results):
    """`results` is a list of analyze() outputs, oldest first. Returns a summary dict."""
    if not isinstance(results, list) or not results:
        raise ValueError("Send at least one check-in.")
    if len(results) > MAX_ENTRIES:
        raise ValueError(f"Send at most {MAX_ENTRIES} check-ins.")
    states = [r["predicted_state"] for r in results]
    intensities = [r["predicted_intensity"] for r in results]
    counts = Counter(states)
    dominant, dominant_count = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    streak = 0
    for value in reversed(intensities):
        if value >= HIGH_INTENSITY:
            streak += 1
        else:
            break

    slope = _slope(intensities)
    direction = "rising" if slope > 0.15 else "falling" if slope < -0.15 else "steady"
    return {
        "check_ins": len(results),
        "dominant_state": dominant,
        "dominant_share": round(dominant_count / len(results), 3),
        "state_counts": dict(sorted(counts.items())),
        "average_intensity": round(sum(intensities) / len(intensities), 2),
        "intensity_trend": direction,
        "high_intensity_streak": streak,
        "latest_state": states[-1],
        "uncertain_count": sum(1 for r in results if r.get("uncertain_flag")),
    }
