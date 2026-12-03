"""Shared pytest fixtures."""

import pandas as pd
import pytest


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """Small deterministic dataset for module tests."""
    return pd.DataFrame(
        {
            "amount": [25.5, 42.0, 28.0, 9500.0, 35.0],
            "age": [22, 31, 25, 29, 24],
            "category": ["Food", "Transport", "Food", "Shopping", "Food"],
        }
    )
