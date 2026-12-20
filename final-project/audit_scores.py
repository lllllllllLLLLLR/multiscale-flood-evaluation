"""Compare aligned NetCDF probability grids, without assuming ground truth."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file


def read_grid(path):
    with netcdf_file(str(path), mmap=False) as ds:
        var = ds.variables["M1_score_ERA5"]
        if var.dimensions != ("time", "latitude", "longitude"):
            raise ValueError(f"{path}: unexpected axis order")
        values = var[:].copy()
        axes = {}
        for name in var.dimensions:
            axis = ds.variables[name]
            axes[name] = (axis[:].copy(), getattr(axis, "units", None),
                          getattr(axis, "calendar", None))
    if not values.size or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError(f"{path}: expected finite probabilities")
    return values, axes


def compare(first, second, threshold=.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    a, left = read_grid(first)
    b, right = read_grid(second)
    for name, (coords, units, calendar) in left.items():
        other, units_b, calendar_b = right[name]
        if (units, calendar) != (units_b, calendar_b) or not np.array_equal(coords, other):
            raise ValueError(f"Unaligned {name} axis")
    return {"cells": a.size, "mean_absolute_difference": float(np.mean(np.abs(a-b))),
            "threshold": threshold, "disagreement": float(np.mean((a >= threshold) != (b >= threshold)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--threshold", type=float, default=.5)
    print(compare(**vars(parser.parse_args())))
