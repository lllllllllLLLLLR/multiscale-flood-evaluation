"""Small fit and restore test that does not require the private training grids."""
import tempfile
import threading
import unittest
from pathlib import Path
import numpy as np
from src.baseline_model01 import BaseLineModel


class CheckpointTests(unittest.TestCase):
    def test_pipeline_roundtrip(self):
        wrapper = BaseLineModel.__new__(BaseLineModel)
        wrapper.seed = 7
        wrapper.is_cross_val = False
        wrapper.eval_metric_GA = "roc_auc"
        wrapper.labels = threading.Lock()
        wrapper.dataset_limits = dict.fromkeys(
            ["train", "val", "test", "all", "inf"], {"start": None, "end": None})
        x = np.array([[0., 1], [1., np.nan], [0., 3], [1., 5]] * 4)
        y = np.array([0, 1, 0, 1] * 4)
        wrapper.get_features_and_targets = lambda *args: (x, y)
        wrapper.split_subset_date = lambda X, target, **kw: (X, target)
        model, score = wrapper.train_flood_prediction_model([0, 1], False, 8, 3, 1, 1)
        self.assertTrue(np.isfinite(score))
        self.assertEqual(model.steps[0][1].statistics_[1], 3)
        with tempfile.TemporaryDirectory() as tmp:
            name = Path(tmp) / "fitted"
            wrapper.save_to_disk(name)
            restored = BaseLineModel.__new__(BaseLineModel).load_from_disk(name)
            np.testing.assert_allclose(model.predict_proba(x), restored.model.predict_proba(x))
