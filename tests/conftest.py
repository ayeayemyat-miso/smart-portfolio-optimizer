import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import market_data  # noqa: E402
from core.universe import BENCHMARKS, STOCKS  # noqa: E402


@pytest.fixture(autouse=True)
def empty_cache():
    market_data._cache.clear()


@pytest.fixture
def prices():
    """Test-only prices. The app itself has no invented data."""
    rng = np.random.default_rng(7)
    names = list(STOCKS) + list(BENCHMARKS)
    days = pd.bdate_range("2024-01-01", periods=500)
    m = rng.normal(0, 0.009, (500, 1))
    m += 0.0006 - m.mean()      # a rising market, whatever the draw
    r = m * rng.uniform(0.6, 1.5, len(names)) + rng.normal(0.0002, 0.012, (500, len(names)))
    r[:, -len(BENCHMARKS):] = m + rng.normal(0, 0.001, (500, len(BENCHMARKS)))
    close = pd.DataFrame(100 * (1 + r).cumprod(axis=0), days, names)
    return close, pd.DataFrame(0.0, days, names)
