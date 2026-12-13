"""Analyse a check-in from the terminal.

    python cli.py "I can't switch off and my mind keeps racing" --sleep 5 --stress 4
    python cli.py "calm morning walk" --explain
    echo "long day, so tired" | python cli.py -
"""

import argparse
import json
from pathlib import Path
import sys

from emotion_model import EmotionModel


def build_parser():
    parser = argparse.ArgumentParser(description="Analyse one check-in with the local model.")
    parser.add_argument("text", help='journal text, or "-" to read it from standard input')
    parser.add_argument("--sleep", type=float, dest="sleep_hours")
    parser.add_argument("--energy", type=float, dest="energy_level", help="1-5")
    parser.add_argument("--stress", type=float, dest="stress_level", help="1-5")
    parser.add_argument("--time-of-day", dest="time_of_day", choices=["morning", "afternoon", "evening", "night"])
    parser.add_argument("--explain", action="store_true", help="also show the words that supported the prediction")
    return parser


def main(argv=None, stdin=None):
    args = build_parser().parse_args(argv)
    text = (stdin or sys.stdin).read() if args.text == "-" else args.text
    payload = {"journal_text": text}
    for key in ("sleep_hours", "energy_level", "stress_level", "time_of_day"):
        value = getattr(args, key)
        if value is not None:
            payload[key] = value
    model = EmotionModel(Path(__file__).with_name("train_data.csv"))
    try:
        result = model.analyze(payload)
        if args.explain:
            result["supporting_words"] = model.explain(payload)["supporting_words"]
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
