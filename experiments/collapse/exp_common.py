"""Shared harness: identical data for the frozen and the new model.

Data comes from the frozen repo's Data_Generation.py, loaded by file path so it works from
either environment (it only imports numpy). That removes data generation as a variable --
both models see byte-identical X, y and g.
"""

import importlib.util
import json
from pathlib import Path

FROZEN_ROOT = Path("/home/tyellins/projects/causal_flow/event_causality/AISTATS_2026")
DATASETS = ["Syn1", "Syn2", "Syn3", "Syn4", "Syn5", "Syn6"]

_DG = None


def _data_generation():
    global _DG
    if _DG is None:
        path = FROZEN_ROOT / "utils" / "Data_Generation.py"
        spec = importlib.util.spec_from_file_location("_frozen_data_generation", path)
        _DG = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_DG)
    return _DG


def make_data(dataset, seed, n=10_000, num_features=11):
    """The frozen repo's own data, with its train/test seed convention (s, s+1)."""
    dg = _data_generation()
    x_train, y_train, _ = dg.generate_data(
        n=n, data_type=dataset, seed=seed, out="Y", num_features=num_features
    )
    x_test, y_test, g_test = dg.generate_data(
        n=n, data_type=dataset, seed=seed + 1, out="Y", num_features=num_features
    )
    return x_train, y_train, x_test, y_test, g_test


def fingerprint(dataset, seed):
    """Cheap proof that both environments really see the same arrays."""
    import numpy as np
    xtr, ytr, xte, yte, g = make_data(dataset, seed)
    return {
        "x_train": round(float(np.sum(xtr)), 9),
        "y_train": round(float(np.sum(ytr)), 9),
        "x_test": round(float(np.sum(xte)), 9),
        "g_test": round(float(np.sum(g)), 9),
    }


def save(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
