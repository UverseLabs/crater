import os
from collections.abc import Iterator

import pytest

import crater


@pytest.fixture(scope="session")
def _shared_gpu() -> Iterator[crater.Gpu]:
    try:
        gpu = crater.Gpu()
    except crater.GpuUnavailableError as error:
        if os.environ.get("CRATER_NEEDS_GPU"):
            raise
        pytest.skip(str(error))
    yield gpu
    gpu.close()


@pytest.fixture
def gpu(_shared_gpu: crater.Gpu) -> crater.Gpu:
    return _shared_gpu


@pytest.fixture
def own_gpu(_shared_gpu: crater.Gpu) -> Iterator[crater.Gpu]:
    """For tests that break it."""
    own = crater.Gpu()
    yield own
    own.close()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if {"gpu", "own_gpu"} & set(getattr(item, "fixturenames", ())) or "[gpu" in item.name:
            item.add_marker(pytest.mark.gpu)
