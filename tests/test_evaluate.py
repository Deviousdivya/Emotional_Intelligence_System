import unittest
from pathlib import Path

from emotion_model import EmotionModel
from evaluate import cross_validate

ROWS = EmotionModel(Path(__file__).resolve().parent.parent / "train_data.csv").rows


class CrossValidateTests(unittest.TestCase):
    def test_accuracy_is_a_valid_fraction_and_deterministic(self):
        first, recall = cross_validate(ROWS, "emotional_state", folds=4)
        second, _ = cross_validate(ROWS, "emotional_state", folds=4)
        self.assertEqual(first, second)
        self.assertTrue(0 <= first <= 1)
        self.assertTrue(all(0 <= value <= 1 for value in recall.values()))

    def test_beats_random_guessing(self):
        accuracy, recall = cross_validate(ROWS, "emotional_state", folds=4)
        self.assertGreater(accuracy, 1 / len(recall))

    def test_rejects_bad_fold_counts(self):
        with self.assertRaises(ValueError):
            cross_validate(ROWS, "emotional_state", folds=1)
        with self.assertRaises(ValueError):
            cross_validate(ROWS[:3], "emotional_state", folds=5)


if __name__ == "__main__":
    unittest.main()
