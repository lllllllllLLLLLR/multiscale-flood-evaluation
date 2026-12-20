import tempfile
import unittest
from pathlib import Path

from scipy.io import netcdf_file
from audit_scores import compare


def make_file(path, scores, latitude=42):
    with netcdf_file(str(path), "w") as ds:
        axes = {"time": [0], "latitude": [latitude], "longitude": [1, 2]}
        for key, values in axes.items():
            ds.createDimension(key, len(values))
            ds.createVariable(key, "d", (key,))[:] = values
        ds.createVariable("M1_score_ERA5", "d", tuple(axes))[:] = scores


class ScoreChecks(unittest.TestCase):
    def test_alignment_and_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.nc", Path(tmp)/"b.nc"
            make_file(a, [0, .5])
            make_file(b, [.1, .4])
            out = compare(a, b)
            self.assertAlmostEqual(out["mean_absolute_difference"], .1)
            self.assertEqual(out["disagreement"], .5)
            make_file(b, [.1, .4], latitude=43)
            with self.assertRaisesRegex(ValueError, "latitude"):
                compare(a, b)
            make_file(b, [.1, float("nan")])
            with self.assertRaisesRegex(ValueError, "probabilities"):
                compare(a, b)
