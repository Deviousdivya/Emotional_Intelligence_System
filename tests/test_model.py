"""Unit tests for the dependency-free emotion model (run with: python -m unittest discover -s tests -t .)."""

from pathlib import Path
import unittest

from emotion_model import EmotionModel, HybridNaiveBayes, number, tokenize

ROOT = Path(__file__).resolve().parent.parent
MODEL = EmotionModel(ROOT / "train_data.csv")


class HelperTests(unittest.TestCase):
    def test_tokenize_lowercases_and_drops_punctuation(self):
        self.assertEqual(tokenize("I'm Tired, but OK!"), ["i'm", "tired", "but", "ok"])

    def test_tokenize_handles_none_and_empty(self):
        self.assertEqual(tokenize(None), [])
        self.assertEqual(tokenize(""), [])

    def test_number_parses_and_rejects(self):
        self.assertEqual(number("3.5"), 3.5)
        self.assertIsNone(number("abc"))
        self.assertIsNone(number(None))
        self.assertIsNone(number(float("nan")))
        self.assertIsNone(number(float("inf")))


class NaiveBayesTests(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        row = {"journal_text": "I feel calm and rested", "sleep_hours": 8}
        probabilities = MODEL.state_model.predict_proba(row)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
        self.assertEqual(set(probabilities), set(MODEL.state_model.classes))

    def test_predict_returns_most_probable_label(self):
        label, probabilities = MODEL.state_model.predict({"journal_text": "so much to do, I can't breathe"})
        self.assertEqual(label, max(probabilities, key=probabilities.get))

    def test_rows_without_a_label_are_ignored(self):
        rows = [
            {"journal_text": "happy", "emotional_state": "calm"},
            {"journal_text": "no label here", "emotional_state": ""},
        ]
        model = HybridNaiveBayes(rows, "emotional_state")
        self.assertEqual(model.total_rows, 1)
        self.assertEqual(model.classes, ["calm"])

    def test_model_prefers_class_seen_in_training(self):
        rows = [{"journal_text": "sunshine garden", "emotional_state": "calm"}] * 5 + [
            {"journal_text": "deadline panic", "emotional_state": "stressed"}
        ] * 5
        model = HybridNaiveBayes(rows, "emotional_state")
        self.assertEqual(model.predict({"journal_text": "deadline panic"})[0], "stressed")
        self.assertEqual(model.predict({"journal_text": "sunshine garden"})[0], "calm")


class PrepareInputTests(unittest.TestCase):
    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            EmotionModel._prepare_input({"journal_text": "   "})

    def test_missing_text_is_rejected(self):
        with self.assertRaises(ValueError):
            EmotionModel._prepare_input({})

    def test_overlong_text_is_rejected(self):
        with self.assertRaises(ValueError):
            EmotionModel._prepare_input({"journal_text": "a" * 5001})

    def test_numeric_fields_are_clamped(self):
        row = EmotionModel._prepare_input(
            {"journal_text": "ok", "sleep_hours": 99, "energy_level": 0, "stress_level": 12, "duration_min": -5}
        )
        self.assertEqual(row["sleep_hours"], 24)
        self.assertEqual(row["energy_level"], 1)
        self.assertEqual(row["stress_level"], 5)
        self.assertEqual(row["duration_min"], 0)

    def test_defaults_are_applied(self):
        row = EmotionModel._prepare_input({"journal_text": "ok"})
        self.assertEqual((row["sleep_hours"], row["energy_level"], row["stress_level"], row["duration_min"]), (7, 3, 3, 10))
        self.assertEqual(row["time_of_day"], "afternoon")

    def test_garbage_numbers_fall_back_to_defaults(self):
        row = EmotionModel._prepare_input({"journal_text": "ok", "sleep_hours": "lots"})
        self.assertEqual(row["sleep_hours"], 7)

    def test_text_statistics_are_computed(self):
        row = EmotionModel._prepare_input({"journal_text": "  one two three  "})
        self.assertEqual(row["word_count"], 3)
        self.assertEqual(row["text_len"], len("one two three"))


class RecommendationTests(unittest.TestCase):
    rec = staticmethod(EmotionModel._recommendation)

    def test_high_intensity_stress_gets_breathing_now(self):
        self.assertEqual(self.rec("overwhelmed", 5, 3, "morning"), ("box_breathing", "now"))
        self.assertEqual(self.rec("stressed", 4, 3, "morning"), ("box_breathing", "now"))

    def test_high_intensity_restless_gets_grounding(self):
        self.assertEqual(self.rec("restless", 4, 3, "morning"), ("grounding", "within_15_min"))

    def test_low_energy_suggests_rest(self):
        self.assertEqual(self.rec("neutral", 2, 1, "morning"), ("rest", "now"))

    def test_night_falls_back_to_sound_therapy(self):
        self.assertEqual(self.rec("mixed", 2, 3, "night"), ("sound_therapy", "tonight"))

    def test_focused_goes_to_deep_work(self):
        self.assertEqual(self.rec("focused", 2, 4, "morning"), ("deep_work", "now"))


class AnalyzeTests(unittest.TestCase):
    def test_response_shape(self):
        result = MODEL.analyze({"journal_text": "I feel overwhelmed by everything today", "stress_level": 5})
        for key in (
            "predicted_state", "predicted_intensity", "confidence", "uncertain_flag",
            "what_to_do", "when_to_do", "support_message", "state_scores", "intensity_scores",
        ):
            self.assertIn(key, result)
        self.assertIn(result["predicted_state"], MODEL.state_model.classes)
        self.assertTrue(1 <= result["predicted_intensity"] <= 5)
        self.assertTrue(0 <= result["confidence"] <= 1)
        self.assertEqual(result["uncertain_flag"], result["confidence"] < 0.6)

    def test_state_scores_are_sorted_and_total_about_100(self):
        result = MODEL.analyze({"journal_text": "calm morning walk"})
        scores = list(result["state_scores"].values())
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertAlmostEqual(sum(scores), 100, delta=1)

    def test_invalid_input_raises(self):
        with self.assertRaises(ValueError):
            MODEL.analyze({"journal_text": ""})

    def test_training_overview_matches_csv(self):
        self.assertEqual(sum(MODEL.state_counts.values()), len(MODEL.rows))


if __name__ == "__main__":
    unittest.main()


class ExplainTests(unittest.TestCase):
    ROWS = [{"journal_text": "sunshine garden calm", "emotional_state": "calm"}] * 6 + [
        {"journal_text": "deadline panic hurry", "emotional_state": "stressed"}
    ] * 6

    def test_words_that_favour_the_label_rank_first(self):
        model = HybridNaiveBayes(self.ROWS, "emotional_state")
        words = model.explain_words("sunshine and a deadline", "calm")
        self.assertEqual(words[0][0], "sunshine")
        self.assertGreater(words[0][1], 0)
        self.assertLess(dict(words)["deadline"], 0)

    def test_unseen_words_are_skipped_and_top_is_respected(self):
        model = HybridNaiveBayes(self.ROWS, "emotional_state")
        words = model.explain_words("zzzz sunshine garden calm", "calm", top=2)
        self.assertEqual(len(words), 2)
        self.assertNotIn("zzzz", dict(words))

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(ValueError):
            HybridNaiveBayes(self.ROWS, "emotional_state").explain_words("x", "nope")

    def test_explain_only_returns_supporting_words(self):
        result = MODEL.explain({"journal_text": "I feel overwhelmed and cannot cope with everything"})
        self.assertIn(result["predicted_state"], MODEL.state_model.classes)
        self.assertTrue(all(item["weight"] > 0 for item in result["supporting_words"]))
        self.assertLessEqual(len(result["supporting_words"]), 5)

    def test_explain_validates_input_like_analyze(self):
        with self.assertRaises(ValueError):
            MODEL.explain({"journal_text": ""})


class BatchTests(unittest.TestCase):
    def test_results_line_up_with_inputs_and_bad_entries_do_not_fail_the_rest(self):
        results = MODEL.analyze_many([{"journal_text": "calm and steady"}, {"journal_text": ""}, "nope", {"journal_text": "so tired"}])
        self.assertEqual(len(results), 4)
        self.assertIn("predicted_state", results[0])
        self.assertIn("error", results[1])
        self.assertIn("error", results[2])
        self.assertIn("predicted_state", results[3])

    def test_batch_matches_single_analysis(self):
        payload = {"journal_text": "I feel focused today", "energy_level": 4}
        self.assertEqual(MODEL.analyze_many([payload])[0], MODEL.analyze(payload))

    def test_batch_size_limits(self):
        with self.assertRaises(ValueError):
            MODEL.analyze_many([])
        with self.assertRaises(ValueError):
            MODEL.analyze_many([{"journal_text": "x"}] * (EmotionModel.MAX_BATCH + 1))
        with self.assertRaises(ValueError):
            MODEL.analyze_many({"journal_text": "x"})


class TemperatureTests(unittest.TestCase):
    ROW = {"journal_text": "so much to do and no time", "stress_level": 4}

    def test_default_temperature_changes_nothing(self):
        self.assertEqual(MODEL.state_model.predict_proba(self.ROW), MODEL.state_model.predict_proba(self.ROW, 1.0))

    def test_higher_temperature_is_less_confident_and_still_sums_to_one(self):
        cool = MODEL.state_model.predict_proba(self.ROW, 0.5)
        warm = MODEL.state_model.predict_proba(self.ROW, 3.0)
        self.assertGreater(max(cool.values()), max(warm.values()))
        self.assertAlmostEqual(sum(warm.values()), 1.0, places=6)

    def test_temperature_never_changes_the_top_class(self):
        for temperature in (0.5, 1.0, 2.0, 5.0):
            self.assertEqual(MODEL.state_model.predict(self.ROW, temperature)[0], MODEL.state_model.predict(self.ROW)[0])

    def test_non_positive_temperature_is_rejected(self):
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                MODEL.state_model.predict_proba(self.ROW, bad)


class CalibratedModelTests(unittest.TestCase):
    PAYLOAD = {"journal_text": "I feel completely overwhelmed by work and deadlines", "stress_level": 5}

    def test_default_model_is_unchanged(self):
        self.assertEqual(EmotionModel(ROOT / "train_data.csv").analyze(self.PAYLOAD), MODEL.analyze(self.PAYLOAD))

    def test_a_calibrated_model_is_less_confident_but_predicts_the_same_state(self):
        calibrated = EmotionModel(ROOT / "train_data.csv", state_temperature=3.0, intensity_temperature=8.0)
        a, b = MODEL.analyze(self.PAYLOAD), calibrated.analyze(self.PAYLOAD)
        self.assertEqual(a["predicted_state"], b["predicted_state"])
        self.assertLess(b["confidence"], a["confidence"])

    def test_bad_temperatures_are_rejected(self):
        with self.assertRaises(ValueError):
            EmotionModel(ROOT / "train_data.csv", state_temperature=0)
