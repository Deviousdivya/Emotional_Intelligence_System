from itertools import product
from pathlib import Path
import unittest

from catalog import ACTIONS, STATES, TIMINGS, describe
from emotion_model import EmotionModel

MODEL = EmotionModel(Path(__file__).resolve().parent.parent / "train_data.csv")


class CatalogTests(unittest.TestCase):
    def test_every_state_the_model_can_predict_is_described(self):
        for state in MODEL.state_model.classes:
            self.assertIn(state, STATES)

    def test_every_recommendation_the_rules_can_return_is_described(self):
        for state, intensity, energy, tod in product(list(STATES) + ["unknown"], range(1, 6), range(1, 6), ["morning", "night"]):
            action, timing = EmotionModel._recommendation(state, intensity, energy, tod)
            self.assertIn(action, ACTIONS, (state, intensity, energy, tod))
            self.assertIn(timing, TIMINGS, (state, intensity, energy, tod))

    def test_every_description_is_a_real_sentence(self):
        for table in (STATES, ACTIONS, TIMINGS):
            for name, text in table.items():
                self.assertTrue(text.endswith("."), name)
                self.assertGreater(len(text), 8, name)

    def test_describe_handles_known_unknown_and_missing(self):
        out = describe("calm", "rest", "now")
        self.assertTrue(all(out.values()))
        self.assertEqual(describe("nope"), {"state": None, "action": None, "timing": None})
        self.assertEqual(describe(action="rest")["state"], None)


if __name__ == "__main__":
    unittest.main()
