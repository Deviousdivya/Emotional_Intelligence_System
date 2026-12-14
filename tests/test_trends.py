from pathlib import Path
import unittest

from emotion_model import EmotionModel
from trends import MAX_ENTRIES, summarize

MODEL = EmotionModel(Path(__file__).resolve().parent.parent / "train_data.csv")


def result(state, intensity, uncertain=False):
    return {"predicted_state": state, "predicted_intensity": intensity, "uncertain_flag": uncertain}


class SummarizeTests(unittest.TestCase):
    def test_dominant_state_and_counts(self):
        out = summarize([result("calm", 2), result("calm", 2), result("restless", 3)])
        self.assertEqual(out["dominant_state"], "calm")
        self.assertEqual(out["state_counts"], {"calm": 2, "restless": 1})
        self.assertEqual(out["dominant_share"], 0.667)
        self.assertEqual(out["latest_state"], "restless")

    def test_ties_break_alphabetically(self):
        self.assertEqual(summarize([result("focused", 3), result("calm", 3)])["dominant_state"], "calm")

    def test_trend_direction(self):
        self.assertEqual(summarize([result("calm", i) for i in (1, 2, 3, 4, 5)])["intensity_trend"], "rising")
        self.assertEqual(summarize([result("calm", i) for i in (5, 4, 3, 2, 1)])["intensity_trend"], "falling")
        self.assertEqual(summarize([result("calm", 3)] * 4)["intensity_trend"], "steady")

    def test_high_intensity_streak_counts_from_the_latest(self):
        self.assertEqual(summarize([result("x", 5), result("x", 2), result("x", 4), result("x", 5)])["high_intensity_streak"], 2)
        self.assertEqual(summarize([result("x", 5), result("x", 2)])["high_intensity_streak"], 0)

    def test_average_and_uncertain_count(self):
        out = summarize([result("a", 2, True), result("a", 4, False)])
        self.assertEqual(out["average_intensity"], 3.0)
        self.assertEqual(out["uncertain_count"], 1)

    def test_limits(self):
        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            summarize([result("a", 1)] * (MAX_ENTRIES + 1))


class ModelTrendsTests(unittest.TestCase):
    def test_trends_end_to_end(self):
        out = MODEL.trends([{"journal_text": "calm and rested"}, {"journal_text": "so overwhelmed today"}])
        self.assertEqual(out["check_ins"], 2)
        self.assertIn(out["dominant_state"], MODEL.state_model.classes)

    def test_a_bad_entry_names_its_position(self):
        with self.assertRaisesRegex(ValueError, "Check-in 2"):
            MODEL.trends([{"journal_text": "fine"}, {"journal_text": ""}])


if __name__ == "__main__":
    unittest.main()
