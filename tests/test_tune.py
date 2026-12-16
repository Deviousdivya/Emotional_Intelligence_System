from pathlib import Path
import unittest

from emotion_model import EmotionModel
from tune import accuracy, tune

ROWS = EmotionModel(Path(__file__).resolve().parent.parent / "train_data.csv").rows[:400]


class TuneTests(unittest.TestCase):
    def test_accuracy_is_a_fraction_and_deterministic(self):
        a = accuracy(ROWS, "emotional_state", 0.8, folds=3)
        self.assertTrue(0 <= a <= 1)
        self.assertEqual(a, accuracy(ROWS, "emotional_state", 0.8, folds=3))

    def test_tune_returns_the_best_value_in_the_grid(self):
        best, scores = tune(ROWS, "emotional_state", folds=3, grid=(0.3, 0.8, 2.0))
        self.assertIn(best, (0.3, 0.8, 2.0))
        self.assertEqual(scores[best], max(scores.values()))

    def test_bad_folds_are_rejected(self):
        with self.assertRaises(ValueError):
            accuracy(ROWS, "emotional_state", 0.8, folds=1)


if __name__ == "__main__":
    unittest.main()
