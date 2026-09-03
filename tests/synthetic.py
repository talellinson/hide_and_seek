"""The Syn1-Syn6 synthetic benchmarks -- a thin shim over the real generator.

The generator itself lives in ``experiments/synthetic/data_generation_hs.py``, which is not
an importable package, so it is loaded by file path the way
``experiments/collapse/exp_common.py`` loads its own. This module keeps the small surface
the tests and the collapse experiments already import (``generate``, ``train_test``,
``DATASETS``, ``SWITCH_FEATURE``, ``NUM_FEATURES``) so none of them need to change.

The two used to be separate implementations of the same thing, and produced bit-identical
X, y and g; ``tests/test_data_generation_hs.py`` is what keeps the generator honest now.
"""

import importlib.util
from pathlib import Path

_GENERATOR_PATH = (
    Path(__file__).resolve().parent.parent / "experiments" / "synthetic" / "data_generation_hs.py"
)


def _load_generator():
    spec = importlib.util.spec_from_file_location("data_generation_hs", _GENERATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


data_generation_hs = _load_generator()

SWITCH_FEATURE = data_generation_hs.SWITCH_FEATURE
NUM_FEATURES = data_generation_hs.NUM_FEATURES
DATASETS = data_generation_hs.DATASETS


def generate(name, n=10_000, seed=0, num_features=NUM_FEATURES):
    """Returns ``(X, y_onehot, g)`` for one benchmark."""
    return data_generation_hs.generate_data(
        n=n, data_type=name, seed=seed, out="Y", num_features=num_features
    )


def train_test(name, n=10_000, seed=0, num_features=NUM_FEATURES):
    """Train and test splits drawn independently, as the benchmarks are used."""
    return data_generation_hs.train_test(
        data_type=name, n=n, seed=seed, out="Y", num_features=num_features
    )
