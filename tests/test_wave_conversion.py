"""Tests for the standard-air wavelength conversion (Ciddor 1996, eq. 1)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import galspec  # noqa: E402
from galspec import utils  # noqa: E402


@pytest.mark.parametrize(
    ("wave_vac", "expected_air"),
    [
        (5000.0, 4998.605519970397),
        (6562.8, 6560.987513822654),
    ],
)
def test_scalar_reference_values(wave_vac, expected_air):
    converted = utils.vac_to_air(wave_vac)
    assert np.ndim(converted) == 0
    assert np.isfinite(converted)
    assert converted < wave_vac
    assert float(converted) == pytest.approx(expected_air, abs=1e-10)


def test_vector_matches_elements_and_top_level_export():
    assert galspec.vac_to_air is utils.vac_to_air
    wave_vac = np.array([5000.0, 6562.8, 22000.0])
    expected_air = np.array([4998.605519970397, 6560.987513822654,
                             21993.997017985315])
    converted = galspec.vac_to_air(wave_vac)
    assert isinstance(converted, np.ndarray)
    assert converted.shape == wave_vac.shape
    assert np.all(converted < wave_vac)
    np.testing.assert_allclose(
        converted, expected_air, rtol=0.0, atol=1e-10
    )
    np.testing.assert_allclose(
        [utils.vac_to_air(value) for value in wave_vac],
        converted, rtol=0.0, atol=0.0,
    )
    np.testing.assert_allclose(
        utils.vac_to_air(list(wave_vac)), converted, rtol=0.0, atol=0.0
    )
