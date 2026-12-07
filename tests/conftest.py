"""Shared pytest fixtures for the test suite."""

import pytest

from src import config as config_lib


@pytest.fixture
def config() -> config_lib.SimulationConfig:
    """A standard SimulationConfig used across most tests."""
    return config_lib.SimulationConfig(
        s0=100.0,
        mu=0.1,
        sigma=0.002,
        T=1.0,
        n_steps=100,
        A=140.0,
        k=1.5,
    )
