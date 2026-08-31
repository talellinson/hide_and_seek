import os

import pytest
import torch


def _resolve_device() -> str:
    """CUDA when it is available, unless HNS_TEST_DEVICE says otherwise."""
    requested = os.environ.get("HNS_TEST_DEVICE")
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def pytest_report_header(config):
    device = _resolve_device()
    name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    return f"hide-and-seek: testing on {device} ({name})"


@pytest.fixture(scope="session")
def device() -> str:
    """Device under test. Set HNS_TEST_DEVICE=cpu to force the CPU path."""
    resolved = _resolve_device()
    if resolved.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("HNS_TEST_DEVICE requested CUDA but it is not available")
    return resolved
