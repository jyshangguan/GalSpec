"""Native JAX SPS model tests plus optional pPXF oracle parity.

The synthetic archive needs no pPXF; native construction and prediction are
also exercised with pPXF imports blocked.  Forward oracle parity runs only when
pPXF and the supplied libraries are available.  Kinematics, gradients,
irregular grids and serialisation use a small template-aligned analytic
Gaussian FFT reference.  A short, seeded JNesty smoke test runs on the native
models when ``jnesty`` is installed.
"""

from __future__ import annotations

import builtins
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("GALSPEC_JAX_X64", "1")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from galspec import jax_models as jxm  # noqa: E402
from galspec.jax_models.serialization import (  # noqa: E402
    deserialize_jax_model_tree,
    serialize_jax_model_tree,
)

C_KM_S = 299792.458
VELSCALE = 70.0
DATA_DIR = ROOT / "galspec" / "data" / "sps"
LIBRARY_FILES = {
    "xsl": "spectra_xsl_9.0.npz",
    "emiles": "spectra_emiles_9.0.npz",
    "fsps": "spectra_fsps_9.0.npz",
    "galaxev": "spectra_galaxev_9.0.npz",
}
_AGES = np.array([0.5, 5.0])
_METALS = np.array([-0.5, 0.25])


@pytest.fixture(autouse=True)
def _deterministic_fft_device():
    """Prefer CPU so large supplied-library FFTs match the CPU pPXF oracle."""
    try:
        cpu = jax.devices("cpu")[0]
    except RuntimeError:  # pragma: no cover - JAX build without a CPU backend
        yield
        return
    with jax.default_device(cpu):
        yield


def _relative_deviation(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"shape mismatch: {a.shape} != {b.shape}"
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    return float(np.max(np.abs(a - b)) / scale)


def _central_difference(fn, theta, eps_scale=1e-5) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    eps = eps_scale * np.maximum(1.0, np.abs(theta))
    out = np.empty_like(theta)
    for i in range(theta.size):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += eps[i]
        minus[i] -= eps[i]
        out[i] = float(
            (np.asarray(fn(jnp.asarray(plus))) - np.asarray(fn(jnp.asarray(minus))))
            / (2.0 * eps[i])
        )
    return out


def _assert_gradients_match_fd(fn, theta) -> None:
    grad = np.asarray(jax.grad(fn)(jnp.asarray(theta)), dtype=float)
    reference = _central_difference(fn, theta)
    assert np.all(np.isfinite(grad))
    np.testing.assert_allclose(
        grad, reference, rtol=1e-4, atol=1e-5,
        err_msg="JAX gradient disagrees with central finite differences",
    )


def _ppxf_forward(templates, template_wave, x, dv, sigma, velscale):
    """pPXF's Gaussian LOSVD on the complete template grid."""
    from ppxf.ppxf_util import convolve_gauss_hermite

    vsyst = C_KM_S * np.log(template_wave[0] / x[0])
    curves = convolve_gauss_hermite(
        templates, velscale, [float(dv), float(sigma)], x.size, vsyst=vsyst,
    )
    return np.asarray(curves).reshape(x.size, -1).T


def _numpy_forward(templates, dv, sigma, velscale, npix):
    """Analytic Gaussian FFT response for a template-aligned log grid."""
    templates = np.asarray(templates, dtype=float)
    npad = 1 << (max(templates.shape[0], npix) - 1).bit_length()
    k = np.arange(npad // 2 + 1) / (npad // 2)
    kernel = np.exp(
        -0.5 * (np.pi * sigma / velscale * k) ** 2
        - 1j * np.pi * dv / velscale * k
    )
    curves = np.fft.irfft(
        np.fft.rfft(templates, n=npad, axis=0) * kernel[:, None],
        n=npad, axis=0,
    )
    return np.asarray(curves[:npix], dtype=float).T


def _block_ppxf(monkeypatch):
    """Make pPXF unavailable for the rest of the current test."""
    for name in tuple(sys.modules):
        if name == "ppxf" or name.startswith("ppxf."):
            monkeypatch.delitem(sys.modules, name)
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "ppxf" or name.startswith("ppxf."):
            raise ImportError("pPXF is intentionally unavailable in this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)


def _write_synthetic_archive(path: Path) -> None:
    """Write four identifiable templates (2 ages x 2 metallicities)."""
    n_wave = 1500
    lam = 4200.0 * np.exp(np.arange(n_wave) * VELSCALE / C_KM_S)
    patterns = [
        (0.20, ((4861.0, 7.0, 0.55), (5175.0, 10.0, 0.15))),
        (-0.10, ((4861.0, 12.0, 0.18), (5175.0, 12.0, 0.55))),
        (0.35, ((4861.0, 9.0, 0.45), (5890.0, 14.0, 0.35))),
        (-0.30, ((4861.0, 10.0, 0.20), (5175.0, 16.0, 0.45),
                 (5890.0, 10.0, 0.45))),
    ]
    templates = np.empty((n_wave, _AGES.size, _METALS.size))
    k = 0
    for _age in _AGES:
        for _metal in _METALS:
            slope, lines = patterns[k]
            flux = (1.0 + slope * (lam - 5200.0) / 1000.0
                    + 0.04 * np.sin(k * (lam - 4200.0) / 300.0))
            for center, width, depth in lines:
                flux -= depth * np.exp(-0.5 * ((lam - center) / width) ** 2)
            templates[:, k // _METALS.size, k % _METALS.size] = flux
            k += 1
    np.savez(
        path,
        templates=templates,
        masses=np.ones((_AGES.size, _METALS.size)),
        lam=lam,
        ages=_AGES,
        metals=_METALS,
        fwhm=2.5 + 0.0002 * (lam - lam[0]),
    )


@pytest.fixture
def synthetic_archive(tmp_path):
    """Temporary SPS archive, needing neither supplied data nor pPXF."""
    archive = tmp_path / "spectra_synthetic_test.npz"
    _write_synthetic_archive(archive)
    return archive


def _synthetic_model(archive, **kwargs):
    kwargs.setdefault("age_range", (float(_AGES[0]), float(_AGES[-1])))
    kwargs.setdefault("metal_range", (float(_METALS[0]), float(_METALS[-1])))
    return jxm.StellarSPS(
        library="xsl",
        data_dir=str(archive),
        velscale=VELSCALE,
        name="sps",
        **kwargs,
    )


@pytest.fixture
def synthetic_model(synthetic_archive):
    """Small native SPS model backed by a temporary archive."""
    return _synthetic_model(synthetic_archive)


# ---------------------------------------------------------------------------
# Native loading, metadata/selection, prediction and fitting without pPXF
# ---------------------------------------------------------------------------
def test_synthetic_native_build_metadata_and_prediction(
    synthetic_archive, monkeypatch
):
    _block_ppxf(monkeypatch)
    model = _synthetic_model(synthetic_archive)
    assert model.library == "xsl"
    assert model.velscale == VELSCALE
    assert model.data_dir == str(synthetic_archive)
    assert model.n_templates == 4
    assert model.templates.shape == (model.template_wave.size, 4)
    assert np.all(np.isfinite(model.templates))
    assert np.all(np.diff(model.template_wave) > 0)
    np.testing.assert_array_equal(model.ages, _AGES)
    np.testing.assert_array_equal(model.metals, _METALS)
    np.testing.assert_array_equal(model.age_grid, [[0.5, 0.5], [5.0, 5.0]])
    np.testing.assert_array_equal(model.metal_grid, [[-0.5, 0.25], [-0.5, 0.25]])
    assert model.norm.shape == (2, 2) and model.norm[0, 0] > 0
    np.testing.assert_allclose(model.norm, model.norm[0, 0], atol=1e-14)
    assert model.fwhm.shape == model.template_wave.shape
    assert np.all(np.diff(model.fwhm) > 0)

    # Selection is inclusive and happens after the global normalization.
    selected = _synthetic_model(
        synthetic_archive, age_range=(0.5, 0.5), metal_range=(0.25, 0.25)
    )
    assert selected.n_templates == 1
    np.testing.assert_allclose(selected.templates[:, 0], model.templates[:, 1],
                               rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(selected.age_grid, [[0.5]])
    np.testing.assert_array_equal(selected.metal_grid, [[0.25]])
    np.testing.assert_array_equal(selected.ages, [0.5])
    np.testing.assert_array_equal(selected.metals, [0.25])
    assert selected.norm.shape == (1, 1)
    np.testing.assert_allclose(selected.norm, model.norm[0, 0], atol=1e-14)

    # Native prediction uses a simple analytic Fourier Gaussian for this grid.
    x = np.asarray(model.template_wave, dtype=float)
    expected = _numpy_forward(
        model.templates, -72.0, 139.0, model.velscale, x.size
    )
    actual = np.asarray(model.design_matrix(x, -72.0, 139.0))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-11)
    coefficients = np.array([0.8, 0.25, 0.6, 0.15])
    theta = np.asarray(model.get_free_params(), dtype=float)
    theta[:4] = coefficients
    theta[-2:] = [-72.0, 139.0]
    np.testing.assert_allclose(
        np.asarray(model.flux(x, theta), dtype=float), coefficients @ expected,
        rtol=0.0, atol=1e-11,
    )


# ---------------------------------------------------------------------------
# Optional pPXF forward/fit parity across the supplied libraries
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("library", tuple(LIBRARY_FILES))
def test_ppxf_finite_fft_forward_parity(library):
    pytest.importorskip("ppxf")
    archive = DATA_DIR / LIBRARY_FILES[library]
    if not archive.is_file():
        pytest.skip(f"SPS archive not present: {archive}")

    from ppxf.sps_util import sps_lib

    with np.load(archive) as payload:
        ages = np.asarray(payload["ages"], dtype=float)
        metals = np.asarray(payload["metals"], dtype=float)
    age_range = (float(ages[ages.size // 2 - 1]), float(ages[ages.size // 2]))
    metal_range = (
        float(metals[metals.size // 2 - 1]), float(metals[metals.size // 2])
    )
    model = jxm.StellarSPS(
        library=library, velscale=VELSCALE,
        age_range=age_range, metal_range=metal_range,
    )
    sps = sps_lib(
        str(archive), VELSCALE, age_range=age_range, metal_range=metal_range
    )

    native = np.asarray(sps.templates).reshape(sps.templates.shape[0], -1)
    assert model.templates.shape == native.shape
    np.testing.assert_allclose(model.templates, native, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        model.template_wave, sps.lam_temp, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(model.age_grid, sps.age_grid, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(model.metal_grid, sps.metal_grid, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(model.norm, sps.flux, rtol=0.0, atol=1e-14)

    cases = [
        (sps.lam_temp[:777], 0.0, 0.001),
        (sps.lam_temp[:777] * np.exp(0.37 * VELSCALE / C_KM_S), 37.5, 210.0),
        (sps.lam_temp[-777:], -103.7, 22.5),
    ]
    for x, dv, sigma in cases:
        expected = _ppxf_forward(native, sps.lam_temp, x, dv, sigma, VELSCALE)
        actual = np.asarray(model.design_matrix(x, dv, sigma), dtype=float)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_shared_log_rebin_integer_boundary_matches_ppxf():
    """Guard the operation order at an exact (truncated) bin boundary."""
    pytest.importorskip("ppxf")
    from ppxf.ppxf_util import log_rebin as ppxf_log_rebin
    from galspec.stellar_continuum import log_rebin

    lam = np.linspace(4000.0, 9000.0, 50)
    flux = np.sin(np.arange(lam.size) * 0.3)
    lim = 1.5 * lam[[0, -1]] - 0.5 * lam[[1, -2]]
    velscale = C_KM_S * np.diff(np.log(lim)).item() / 15
    actual, actual_ln = log_rebin(lam, flux, velscale=velscale)[:2]
    expected, expected_ln = ppxf_log_rebin(lam, flux, velscale=velscale)[:2]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_ln, expected_ln)


# ---------------------------------------------------------------------------
# JNesty: masked native fitting and a small synthetic sampling smoke test
# ---------------------------------------------------------------------------
def _sps_powerlaw_model(archive, wave=None, *, use_lsf=False):
    """One selected SPS template plus a native power-law continuum."""
    sps = _synthetic_model(
        archive, age_range=(0.5, 0.5), metal_range=(0.25, 0.25)
    )
    continuum = jxm.PowerLaw1D(
        amplitude=0.3, x_0=5000.0, alpha=1.1,
        fixed={"x_0": True}, name="continuum",
    )
    model = sps + continuum
    if use_lsf:
        if wave is None:
            raise ValueError("a full wavelength grid is required for the LSF")
        model = jxm.convolve_lsf_var(
            model, wave,
            (np.array([wave[0], wave[-1]]), np.array([600.0, 1000.0])),
        )
    return sps, model


def _nested_model_and_data(archive, use_lsf):
    """Seeded truth, noisy observations and an exact full-grid selection mask."""
    sps, model = _sps_powerlaw_model(archive)
    wave = np.asarray(sps.template_wave, dtype=float)
    if use_lsf:
        # The variable-LSF kernels are built on the full native grid.
        sps, model = _sps_powerlaw_model(archive, wave, use_lsf=True)

    theta = np.asarray(model.get_free_params(), dtype=float).copy()
    index = {name: i for i, name in enumerate(model.free_param_names)}
    theta[index["amp_0_0"]] = 0.85
    theta[index["dv_0"]] = -47.0
    theta[index["sigma_0"]] = 142.0
    theta[index["amplitude_1"]] = 0.35
    theta[index["alpha_1"]] = 1.15

    model.prepare(wave)
    truth = np.asarray(model.flux(wave, theta), dtype=float)
    rng = np.random.default_rng(20261221)
    noise = 4.0e-3
    flux = truth + noise * rng.standard_normal(wave.size)
    error = np.full(wave.size, noise)
    mask = np.zeros(wave.size, dtype=bool)
    mask[200:-200] = True
    mask[500:530] = mask[900:930] = False
    # Entirely outside the selection: NaN flux and zero error must do nothing.
    flux[~mask] = np.nan
    error[~mask] = 0.0
    return sps, model, wave, theta, flux, error, mask


def _gaussian_loglike(model_flux, flux, error) -> float:
    residual = (np.asarray(flux) - np.asarray(model_flux)) / np.asarray(error)
    return float(-0.5 * np.sum(
        residual ** 2 + np.log(2.0 * np.pi * np.asarray(error) ** 2)
    ))


@pytest.mark.parametrize("use_lsf", [False, True])
def test_seeded_jnesty_nested_smoke_on_sps_and_powerlaw(
    synthetic_archive, tmp_path, use_lsf
):
    """A genuine (tiny) nested run, not a likelihood-only compatibility stub."""
    pytest.importorskip("jnesty")
    from galspec.jnesty_fit import JNesty_Fit
    from galspec.jnesty_fit_io import (
        load_jnesty_fit_from_fits,
        save_jnesty_fit_to_fits,
    )

    sps, model, wave, truth_theta, flux, error, mask = _nested_model_and_data(
        synthetic_archive, use_lsf
    )
    # Component selection: one age/metal template and a free power-law slope;
    # the power-law anchor is fixed and therefore absent from the sample.
    assert sps.n_templates == 1
    np.testing.assert_array_equal(sps.ages, [0.5])
    np.testing.assert_array_equal(sps.metals, [0.25])
    assert len(getattr(model, "inner", model)) == 2
    assert len(model.free_param_names) == 5
    assert not any(name.startswith("x_0") for name in model.free_param_names)

    fit = JNesty_Fit(
        model, wave, flux, error, mask=mask, nlive=16,
        bound="multi", device="cpu",
    )
    selected = mask & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    np.testing.assert_array_equal(fit.wave_eval, wave)
    np.testing.assert_array_equal(fit.wave_use, wave[selected])
    assert tuple(fit.param_names) == tuple(model.free_param_names)

    fit.fit(progress=False, dlogz=0.0, max_iterations=32)
    samples = np.asarray(fit.samples_equal_weight, dtype=float)
    assert fit.n_iterations > 0
    assert samples.ndim == 2
    assert samples.shape[1] == fit.ndim == 5
    assert samples.shape[0] > 0
    assert np.all(np.isfinite(samples))
    assert np.all(np.isfinite(np.asarray(fit.results["logl"])))
    assert np.isfinite(fit.log_evidence) and np.isfinite(fit.log_evidence_err)

    # The real model likelihood is far better than a deliberately wrong model.
    names = list(fit.param_names)
    truth_loglike = fit.log_likelihood(truth_theta)
    wrong_kinematics = truth_theta.copy()
    wrong_kinematics[names.index("dv_0")] += 350.0
    wrong_amplitudes = truth_theta.copy()
    wrong_amplitudes[names.index("amp_0_0")] = 0.0
    wrong_amplitudes[names.index("amplitude_1")] = 0.0
    assert truth_loglike > fit.log_likelihood(wrong_kinematics)
    assert truth_loglike > fit.log_likelihood(wrong_amplitudes)

    logl = np.asarray(fit.results["logl"])
    best = int(np.argmax(logl))
    best_theta = np.asarray(fit.results["samples"][best], dtype=float)
    assert fit.log_likelihood(best_theta) == pytest.approx(
        float(logl[best]), rel=1e-10, abs=1e-7
    )

    if not use_lsf:
        # Persist and restore the explicit selection and its full model grid.
        path = tmp_path / "sps_powerlaw_smoke.fits"
        save_jnesty_fit_to_fits(fit, path)
        loaded = load_jnesty_fit_from_fits(path)
        np.testing.assert_array_equal(loaded.wave_eval, wave)
        np.testing.assert_array_equal(loaded.wave_use, fit.wave_use)
        np.testing.assert_array_equal(
            loaded._likelihood_mask, fit._likelihood_mask
        )
        np.testing.assert_allclose(
            loaded.samples_equal_weight, fit.samples_equal_weight,
            rtol=0.0, atol=1e-12,
        )
        assert loaded.log_evidence == fit.log_evidence


@pytest.mark.parametrize("use_lsf", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_exact_mask_loglike_matches_full_grid_selection(
    synthetic_archive, use_lsf, shared
):
    """Plain, shared and batch log-likes select after full-grid evaluation."""
    pytest.importorskip("jnesty")
    from galspec.jnesty_fit import JNesty_Fit

    _, model, wave, truth_theta, flux, error, mask = _nested_model_and_data(
        synthetic_archive, use_lsf
    )
    fit = JNesty_Fit(
        model, wave, flux, error, mask=mask, nlive=8,
        device="cpu", share_compilation=shared,
    )
    selected = mask & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    np.testing.assert_array_equal(fit.wave_eval, wave)
    np.testing.assert_array_equal(fit.wave_use, wave[selected])
    np.testing.assert_array_equal(fit.flux_use, flux[selected])
    np.testing.assert_array_equal(fit.ferr, error[selected])

    thetas = np.tile(truth_theta, (3, 1))
    names = list(fit.param_names)
    thetas[1, names.index("dv_0")] += 55.0
    thetas[1, names.index("amp_0_0")] *= 0.8
    thetas[2, names.index("alpha_1")] -= 0.2
    thetas[2, names.index("sigma_0")] += 35.0
    expected = []
    for theta in thetas:
        full_flux = np.asarray(model.flux(wave, theta), dtype=float)
        expected.append(_gaussian_loglike(
            full_flux[selected], flux[selected], error[selected]
        ))

    actual = fit.log_likelihood_batch(thetas)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-7)
    for theta, reference in zip(thetas, expected):
        assert fit.log_likelihood(theta) == pytest.approx(
            reference, rel=0.0, abs=1e-7
        )

    if not use_lsf:
        # Without an LSF, excluding off-mask rows is exactly the same as giving
        # the fitter only those coordinates.
        selected_fit = JNesty_Fit(
            model, wave[selected], flux[selected], error[selected],
            nlive=8, device="cpu",
        )
        np.testing.assert_allclose(
            selected_fit.log_likelihood_batch(thetas), expected,
            rtol=0.0, atol=1e-7,
        )
    else:
        # With the variable LSF the full grid matters: smoothing only the
        # selected pixels gives a different, wrong likelihood.
        _, selected_model = _sps_powerlaw_model(
            synthetic_archive, wave[selected], use_lsf=True
        )
        selected_model.prepare(wave[selected])
        selected_flux = np.asarray(
            selected_model.flux(wave[selected], truth_theta), dtype=float
        )
        wrong = _gaussian_loglike(
            selected_flux, flux[selected], error[selected]
        )
        assert abs(wrong - expected[0]) > 1e-3


def test_exact_mask_coordinate_contract_and_invalid_selection(synthetic_archive):
    """The mask is a full-grid boolean selector, not a prefiltered coordinate list."""
    pytest.importorskip("jnesty")
    from galspec.jnesty_fit import JNesty_Fit

    _, model, wave, _, flux, error, mask = _nested_model_and_data(
        synthetic_archive, False
    )
    with pytest.raises(ValueError, match="same shape"):
        JNesty_Fit(model, wave, flux, error, mask=mask[:-1], device="cpu")
    with pytest.raises(ValueError, match="one-dimensional"):
        JNesty_Fit(
            model, wave, flux, error, mask=mask.reshape(1, -1), device="cpu"
        )
    bad_wave = wave.copy()
    bad_wave[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        JNesty_Fit(model, bad_wave, flux, error, mask=mask, device="cpu")
    with pytest.raises(ValueError, match="no valid data"):
        JNesty_Fit(
            model, wave, flux, error, mask=np.zeros_like(mask), device="cpu"
        )

    # Non-boolean 1-D selections are coerced; invalid values outside the mask
    # are silent, while invalid values selected by it are dropped with a warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = JNesty_Fit(
            model, wave, flux, error, mask=mask.astype(np.int8), device="cpu"
        )
    assert not any("Ignoring" in str(item.message) for item in caught)
    np.testing.assert_array_equal(fit.wave_use, wave[mask])

    inside_and_outside = mask.copy()
    inside_and_outside[400:402] = False  # off-mask invalid rows remain untouched
    inside_and_outside[300] = True        # selected row with NaN flux is dropped
    bad_flux = flux.copy()
    bad_flux[300] = np.nan
    with pytest.warns(UserWarning, match="Ignoring"):
        partial = JNesty_Fit(
            model, wave, bad_flux, error,
            mask=inside_and_outside, device="cpu",
        )
    expected = inside_and_outside & np.isfinite(bad_flux) & (error > 0)
    np.testing.assert_array_equal(partial.wave_use, wave[expected])


# ---------------------------------------------------------------------------
# JIT gradients, composition, gapped/irregular grids and serialisation
# ---------------------------------------------------------------------------
def test_jit_gradients_and_composition(synthetic_model):
    model = synthetic_model
    x = np.asarray(model.template_wave, dtype=float)
    target = 1.0 + 0.1 * np.random.default_rng(20261220).standard_normal(x.size)
    theta = np.asarray(model.get_free_params(), dtype=float)
    indices = {name: i for i, name in enumerate(model.free_param_names)}
    theta[indices["dv"]] = 25.0
    theta[indices["sigma"]] = 180.0

    def loss(vector):
        return jnp.mean((model.flux(x, vector) - target) ** 2)

    eager_value = float(loss(jnp.asarray(theta)))
    eager_grad = jax.grad(loss)(jnp.asarray(theta))
    jit_value, jit_grad = jax.jit(jax.value_and_grad(loss))(jnp.asarray(theta))
    np.testing.assert_allclose(np.asarray(jit_value), eager_value,
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jit_grad), np.asarray(eager_grad),
                               rtol=1e-9, atol=1e-10)
    _assert_gradients_match_fd(loss, theta)
    @jax.jit
    def jitted_design(dv, sigma):
        return model.design_matrix(x, dv, sigma)

    jit_design = np.asarray(jitted_design(jnp.asarray(25.0), jnp.asarray(180.0)))
    eager_design = np.asarray(model.design_matrix(x, 25.0, 180.0))
    assert _relative_deviation(jit_design, eager_design) < 1e-9

    continuum = jxm.PowerLaw1D(
        amplitude=0.3, x_0=5500.0, alpha=1.1, fixed={"x_0": True}, name="continuum")
    line = jxm.Line_Gaussian(amplitude=0.2, dv=0.0, sigma=200.0, wavec=5000.0, name="line")
    compound = model + continuum + line
    compound.prepare(x)
    compound_theta = np.asarray(compound.get_free_params(), dtype=float)

    def compound_loss(vector):
        return jnp.mean((compound.flux(x, vector) - target) ** 2)

    value, grad = jax.jit(jax.value_and_grad(compound_loss))(jnp.asarray(compound_theta))
    assert np.isfinite(value) and np.all(np.isfinite(grad))
    _assert_gradients_match_fd(compound_loss, compound_theta)


def test_gapped_and_irregular_grids_and_gradients(synthetic_model):
    model = synthetic_model
    x = np.asarray(model.template_wave, dtype=float)
    dv, sigma = -41.0, 165.0
    full = np.asarray(model.design_matrix(x, dv, sigma), dtype=float)

    indices = np.concatenate((np.arange(200, 450), np.arange(600, 900), np.arange(1100, 1400)))
    x_gapped = x[indices]
    gapped = np.asarray(model.design_matrix(x_gapped, dv, sigma), dtype=float)
    assert gapped.shape == (model.n_templates, indices.size)
    assert _relative_deviation(gapped, full[:, indices]) < 1e-8

    weights = np.sin(np.linspace(0.3, 8.7, x_gapped.size))
    weights /= np.max(np.abs(weights))

    def gapped_scalar(kinematics):
        matrix = model.design_matrix(x_gapped, kinematics[0], kinematics[1])
        return jnp.sum(matrix * weights[None, :])

    kinematics = np.array([-17.0, 155.0], dtype=float)
    jit_grad = np.asarray(jax.jit(jax.grad(gapped_scalar))(jnp.asarray(kinematics)), dtype=float)
    fd_grad = _central_difference(gapped_scalar, kinematics)
    assert np.all(np.isfinite(jit_grad))
    np.testing.assert_allclose(jit_grad, fd_grad, rtol=1e-4, atol=1e-5)

    x_irregular = np.linspace(x[100], x[1200], 333)
    irregular = np.asarray(model.design_matrix(x_irregular, dv, sigma))
    expected_irregular = np.vstack([np.interp(x_irregular, x, row) for row in full])
    assert irregular.shape == (model.n_templates, x_irregular.size)
    assert _relative_deviation(irregular, expected_irregular) < 1e-9

    outside = np.array([x[0] * 0.99, x[-1] * 1.01])
    outside_design = np.asarray(model.design_matrix(outside, dv, sigma))
    assert np.array_equal(outside_design, np.zeros((model.n_templates, outside.size)))


def test_serialization_round_trip_native_and_compound(synthetic_model):
    model = synthetic_model
    x = np.asarray(model.template_wave, dtype=float)
    model.set_value("dv", 41.5)
    model.set_value("sigma", 123.0)
    model.set_value("amp_0", 0.7)
    model.set_value("amp_2", 1.3)
    model.set_fixed("amp_1", True)
    model.set_bounds("amp_2", (0.1, 2.5))

    tree, arrays = serialize_jax_model_tree(model)
    decoded = json.loads(json.dumps(tree, allow_nan=False))
    restored = deserialize_jax_model_tree(decoded, arrays, wave=x)

    assert type(restored) is type(model)
    assert restored.library == model.library
    assert restored.velscale == model.velscale
    assert restored.data_dir == model.data_dir
    assert tuple(restored.age_range) == tuple(model.age_range)
    assert tuple(restored.metal_range) == tuple(model.metal_range)
    assert tuple(restored.free_param_names) == tuple(model.free_param_names)
    for name, value in model.param_dict().items():
        assert np.isclose(restored.param_dict()[name], value)
    assert restored.amp_1.fixed is True
    assert tuple(restored.amp_2.bounds) == (0.1, 2.5)
    np.testing.assert_allclose(restored.templates, model.templates, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(restored.template_wave, model.template_wave, rtol=0.0, atol=1e-12)
    restored_design = np.asarray(restored.design_matrix(x, 41.5, 123.0))
    assert _relative_deviation(restored_design, model.design_matrix(x, 41.5, 123.0)) < 1e-9

    continuum = jxm.PowerLaw1D(
        amplitude=0.3, x_0=5500.0, alpha=1.1, fixed={"x_0": True}, name="continuum")
    compound = model + continuum
    compound.prepare(x)
    theta = np.asarray(compound.get_free_params(), dtype=float)
    compound_tree, compound_arrays = serialize_jax_model_tree(compound)
    compound_tree = json.loads(json.dumps(compound_tree, allow_nan=False))
    restored_compound = deserialize_jax_model_tree(compound_tree, compound_arrays, wave=x)
    assert tuple(restored_compound.free_param_names) == tuple(compound.free_param_names)
    assert _relative_deviation(restored_compound.flux(x, theta), compound.flux(x, theta)) < 1e-9
