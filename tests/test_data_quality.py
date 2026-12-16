from pathlib import Path
import unittest

from data_quality import check
from emotion_model import EmotionModel

ROWS = EmotionModel(Path(__file__).resolve().parent.parent / "train_data.csv").rows


def row(**over):
    base = {"journal_text": "calm day", "emotional_state": "calm", "intensity": "2", "sleep_hours": "7"}
    base.update(over)
    return base


class DataQualityTests(unittest.TestCase):
    def test_the_shipped_training_data_has_no_errors(self):
        errors, _ = check(ROWS)
        self.assertEqual(errors, [])

    def test_empty_text_state_and_bad_intensity_are_errors_with_line_numbers(self):
        errors, _ = check([row(), row(journal_text=" "), row(emotional_state=""), row(intensity="9")])
        text = "\n".join(errors)
        self.assertIn("line 3: empty journal_text", text)
        self.assertIn("line 4: empty emotional_state", text)
        self.assertIn("line 5: intensity '9'", text)

    def test_out_of_range_numbers_warn_and_non_numbers_error(self):
        errors, warnings = check([row(sleep_hours="30"), row(sleep_hours="lots", journal_text="b")])
        self.assertTrue(any("sleep_hours 30 outside" in w for w in warnings))
        self.assertTrue(any("not a number" in e for e in errors))

    def test_duplicates_and_imbalance_warn(self):
        rows = [row(journal_text="same")] * 3 + [row(journal_text=f"t{i}") for i in range(9)] + [row(journal_text="x", emotional_state="stressed")]
        _, warnings = check(rows)
        self.assertTrue(any("duplicate" in w for w in warnings))
        self.assertTrue(any("imbalanced" in w for w in warnings))

    def test_empty_file_and_missing_columns(self):
        self.assertEqual(check([])[0], ["the file has no rows"])
        self.assertIn("missing column: intensity", check([{"journal_text": "a", "emotional_state": "b"}])[0])


if __name__ == "__main__":
    unittest.main()
