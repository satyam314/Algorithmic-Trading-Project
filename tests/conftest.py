import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trading import data as dataset  # noqa: E402


@pytest.fixture(scope="session")
def prices():
    """Deterministic synthetic OHLCV bars — tests must never depend on the network."""
    return dataset.synthetic(dataset.DataRequest("TEST", "2015-01-01", "2023-12-31"), seed=11)
