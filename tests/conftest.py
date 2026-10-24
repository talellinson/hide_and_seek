import pytest
import torch


def pytest_report_header(config):
    if torch.cuda.is_available():
        return f"hide-and-seek: testing on cuda ({torch.cuda.get_device_name(0)})"
    return "hide-and-seek: no CUDA device -- device-dependent tests will skip"


@pytest.fixture(scope="session")
def device() -> str:
    """The device tests run on.

    GPU only. Results are not reproducible across devices -- the same seed gives a different
    model on CPU, and on a different GPU model -- so baselines are recorded per GPU model
    (see test_syn_baselines.py).
    """
    if not torch.cuda.is_available():
        pytest.skip("These tests require a CUDA device.")
    return "cuda"
