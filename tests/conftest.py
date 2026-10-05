"""Pytest fixtures for edge motion tracker."""

import pytest
import numpy as np


@pytest.fixture
def rng():
    return np.random.default_rng(42)
