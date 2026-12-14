import json
from pathlib import Path
import tempfile
import unittest

from emotion_model import EmotionModel
import model_io

ROOT = Path(__file__).resolve().parent.parent
MODEL = EmotionModel(ROOT / "train_data.csv")


class ModelIoTests(unittest.TestCase):
    def test_round_trip_gives_identical_predictions(self):
        copy = model_io.from_dict(json.loads(json.dumps(model_io.to_dict(MODEL.state_model))))
        for text in ("so much to do and no time", "calm walk by the lake", "cannot focus at all", ""):
            row = {"journal_text": text, "sleep_hours": 6, "energy_level": 2, "time_of_day": "night", "ambience_type": "cafe"}
            self.assertEqual(MODEL.state_model.predict_proba(row), copy.predict_proba(row))

    def test_save_and_load_through_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model_io.save(MODEL.state_model, path)
            loaded = model_io.load(path)
        self.assertEqual(loaded.classes, MODEL.state_model.classes)
        self.assertEqual(loaded.total_rows, MODEL.state_model.total_rows)

    def test_intensity_model_round_trips_too(self):
        copy = model_io.from_dict(model_io.to_dict(MODEL.intensity_model))
        row = {"journal_text": "tense and tired", "stress_level": 5}
        self.assertEqual(MODEL.intensity_model.predict(row)[0], copy.predict(row)[0])

    def test_unknown_formats_are_rejected(self):
        with self.assertRaises(ValueError):
            model_io.from_dict({"format": 99})
        with self.assertRaises(ValueError):
            model_io.from_dict([])


if __name__ == "__main__":
    unittest.main()
