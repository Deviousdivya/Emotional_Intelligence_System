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


from evaluate import confusion_and_brier


class ConfusionTests(unittest.TestCase):
    def test_matrix_counts_every_row_once(self):
        matrix, _ = confusion_and_brier(ROWS, "emotional_state", folds=4)
        self.assertEqual(sum(sum(row.values()) for row in matrix.values()), len(ROWS))

    def test_brier_score_beats_a_uniform_guess(self):
        matrix, brier = confusion_and_brier(ROWS, "emotional_state", folds=4)
        k = len(matrix)
        self.assertLess(brier, (k - 1) / k)
        self.assertGreater(brier, 0)

    def test_bad_fold_count_is_rejected(self):
        with self.assertRaises(ValueError):
            confusion_and_brier(ROWS, "emotional_state", folds=1)
