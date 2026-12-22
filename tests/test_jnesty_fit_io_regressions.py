"""Focused regressions for JNesty FITS I/O with masked and convolved fits."""

from __future__ import annotations

import os

os.environ.setdefault("GALSPEC_JAX_X64", "1")

import numpy as np
import pytest
from astropy.io import fits

from galspec import jax_models as jxm
from galspec.jnesty_fit import JNesty_Fit
from galspec.jnesty_fit_io import (
    load_jnesty_fit_from_fits,
    save_jnesty_fit_to_fits,
)

WAVE = np.linspace(4500.0, 7000.0, 600)
NOISE = 5.0e-3


def _fit(use_lsf: bool, *, exact_mask: bool = True):
    pytest.importorskip("jnesty")
    continuum = jxm.PowerLaw1D(
        amplitude=0.4, x_0=5500.0, alpha=1.0,
        fixed={"x_0": True}, name="continuum",
    )
    line = jxm.Line_Gaussian(
        amplitude=1.3, dv=-35.0, sigma=210.0, wavec=5000.0, name="line",
    )
    model = continuum + line
    if use_lsf:
        model = jxm.convolve_lsf_var(
            model, WAVE,
            (np.array([WAVE[0], WAVE[-1]]), np.array([500.0, 1200.0])),
            name="instrument",
        )
    theta = np.asarray(model.get_free_params(), dtype=float)
    model.prepare(WAVE)
    rng = np.random.default_rng(17)
    flux = np.asarray(model.flux(WAVE, theta), dtype=float)
    flux = flux + NOISE * rng.standard_normal(WAVE.size)
    error = np.full(WAVE.size, NOISE)
    mask = np.ones(WAVE.size, dtype=bool)
    mask[:100] = mask[-100:] = False
    mask[220:250] = False
    flux[~mask] = np.nan
    error[~mask] = 0.0
    fit = JNesty_Fit(
        model, WAVE, flux, error, mask=mask if exact_mask else None,
        nlive=8, device="cpu",
    )
    samples = np.vstack((theta, theta + 1e-3))
    fit.samples_equal_weight = samples
    fit.results = {
        "samples": samples,
        "samples_u": np.full(samples.shape, 0.5),
        "logl": np.array([-2.0, -2.1]),
        "logwt": np.log(np.array([0.5, 0.5])),
        "logvol": np.array([-1.0, -1.0]),
    }
    fit.log_evidence = 0.5
    fit.log_evidence_err = 0.1
    fit.n_iterations = 1
    fit.ncall = 2
    fit.runtime_seconds = 0.0
    fit.theta_best = theta.copy()
    return fit, theta


@pytest.mark.parametrize("use_lsf", [False, True])
def test_save_load_restores_exact_mask_likelihood_and_prior(use_lsf, tmp_path):
    fit, theta = _fit(use_lsf)
    path = tmp_path / "masked.fits"
    save_jnesty_fit_to_fits(fit, path)

    # Saving previously raised AttributeError for a convolved compound model.
    with fits.open(path) as hdul:
        table = hdul["MODEL_PARAM"].data
        assert [str(name).strip() for name in table["PARAM_NAME"]] == list(
            fit.model.param_names
        )

    loaded = load_jnesty_fit_from_fits(path)
    assert type(loaded.model) is type(fit.model)
    np.testing.assert_array_equal(loaded.wave_eval, fit.wave_eval)
    np.testing.assert_array_equal(loaded.wave_use, fit.wave_use)
    np.testing.assert_array_equal(loaded._likelihood_mask, fit._likelihood_mask)
    assert loaded._exact_mask is True

    variants = np.vstack((theta, theta + 2e-3))
    np.testing.assert_allclose(
        loaded.log_likelihood_batch(variants),
        fit.log_likelihood_batch(variants), rtol=0.0, atol=1e-10,
    )
    for variant in variants:
        assert loaded.log_likelihood(variant) == pytest.approx(
            fit.log_likelihood(variant), rel=0.0, abs=1e-10
        )
    u = np.array([0.2, 0.4, 0.6, 0.8, 0.3][:fit.ndim])
    np.testing.assert_allclose(
        loaded.prior_transform(u), fit.prior_transform(u), rtol=0.0, atol=1e-14
    )


def test_exact_mask_wave_override_is_rejected(tmp_path):
    fit, _ = _fit(use_lsf=True)
    path = tmp_path / "masked.fits"
    save_jnesty_fit_to_fits(fit, path)

    with pytest.raises(ValueError, match="same shape"):
        load_jnesty_fit_from_fits(path, wave=WAVE[:-1])
    with pytest.raises(ValueError, match="explicit likelihood mask"):
        load_jnesty_fit_from_fits(path, wave=WAVE + 5.0)
    with pytest.raises(ValueError, match="non-empty finite"):
        load_jnesty_fit_from_fits(path, wave=np.where(
            np.arange(WAVE.size) == 0, np.nan, WAVE
        ))


def test_wave_override_for_unmasked_fit_updates_grid(tmp_path):
    fit, theta = _fit(use_lsf=False, exact_mask=False)
    path = tmp_path / "unmasked.fits"
    save_jnesty_fit_to_fits(fit, path)
    shifted = fit.wave_use + 5.0
    loaded = load_jnesty_fit_from_fits(path, wave=shifted)
    np.testing.assert_array_equal(loaded.wave_eval, shifted)
    np.testing.assert_array_equal(loaded.wave_use, shifted)
    assert np.isfinite(loaded.log_likelihood(theta))
