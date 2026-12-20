"""Tests for the JAX stellar-population (SPS) model and direct fitter.

1. Forward parity with pPXF's finite FFT for every supplied SPS archive that is
   present.  pPXF is called with the complete template matrix and an explicit
   fractional-origin ``vsyst`` so its padding matches the exposed model matrix.
2. A small temporary SPS archive generated without relying on the supplied
   files, used to check kinematics/flux recovery, the optional power law and an
   external variable LSF.  These tests are mandatory when pPXF is installed.
3. JIT gradients, composition, gapped/irregular grids and model serialisation.

Run with::

    python -m pytest tests/test_jax_stellar_sps.py -v
"""

from __future__ import annotations

import json
import os
import sys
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
from galspec.jax_models.stellar_sps_fit import fit_stellar_sps  # noqa: E402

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
        fwhm=np.full(n_wave, 2.5),
    )


@pytest.fixture
def synthetic_model(tmp_path):
    """Small SPS model backed by a temporary archive, needing no supplied data."""
    pytest.importorskip("ppxf")
    archive = tmp_path / "spectra_synthetic_test.npz"
    _write_synthetic_archive(archive)
    return jxm.StellarSPS(
        library="xsl",
        data_dir=str(archive),
        velscale=VELSCALE,
        age_range=(float(_AGES[0]), float(_AGES[-1])),
        metal_range=(float(_METALS[0]), float(_METALS[-1])),
        name="sps",
    )


# ---------------------------------------------------------------------------
# pPXF forward parity across the supplied libraries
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


# ---------------------------------------------------------------------------
# Synthetic archive: kinematics, flux, power law and optional LSF
# ---------------------------------------------------------------------------
def test_synthetic_fit_recovers_kinematics_and_flux(synthetic_model):
    model = synthetic_model
    x = np.asarray(model.template_wave, dtype=float)
    true_dv, true_sigma = -83.0, 147.0  # km/s
    curves = _ppxf_forward(
        model.templates, x, x, true_dv, true_sigma, model.velscale
    )
    assert _relative_deviation(
        np.asarray(model.design_matrix(x, true_dv, true_sigma)), curves
    ) < 1e-9

    true_coefficients = np.array([0.9, 0.35, 0.55, 0.2], dtype=float)
    flux = true_coefficients @ curves
    mask = np.ones(x.size, dtype=bool)
    mask[100:140] = False
    mask[1000:1030] = False
    observed = flux.copy()
    observed[~mask] = 1.0e6  # finite but must be completely ignored by the mask
    noise = np.full(x.size, 1.0e-3)
    bounds = {"dv": (-500.0, 500.0), "sigma": (20.0, 400.0)}

    result = fit_stellar_sps(
        model, x, observed, mask=mask, noise=noise, dv0=0.0, sigma0=100.0,
        powerlaw=False, update_model=False, bounds=bounds,
    )
    from ppxf.ppxf import ppxf

    reference = ppxf(
        model.templates, observed, noise, model.velscale, [0.0, 100.0],
        mask=mask, moments=2, degree=-1, mdegree=0, regul=0,
        bounds=list(bounds.values()), quiet=True, ftol=1e-10,
    )
    np.testing.assert_allclose([result.dv, result.sigma], reference.sol, rtol=0, atol=0.1)
    np.testing.assert_allclose(result.best_fit, reference.bestfit, rtol=1e-7, atol=1e-8)

    assert result.success, result.message
    assert result.fit_slope is False and result.lsf_applied is False
    assert result.slope is None and result.powerlaw_amplitude is None
    assert np.allclose(result.dv, true_dv, rtol=0.0, atol=1e-5)
    assert np.allclose(result.sigma, true_sigma, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(
        result.template_coefficients, true_coefficients, rtol=1e-6, atol=1e-6
    )
    assert _relative_deviation(result.best_fit, flux) < 1e-9
    assert np.max(np.abs(result.residuals[mask])) < 1e-8
    assert np.max(np.abs(result.residuals[~mask])) > 1e5
    assert result.dof == int(mask.sum()) - 2 - true_coefficients.size
    assert result.chi2 < 1e-10 and result.reduced_chi2 < 1e-10
    assert np.isclose(float(model.dv), 0.0)
    assert np.isclose(float(model.sigma), 100.0)


def test_synthetic_fit_powerlaw_and_native_update(synthetic_model):
    model = synthetic_model
    x = np.asarray(model.template_wave, dtype=float)
    true_dv, true_sigma = 64.0, 132.0
    true_coefficients = np.array([0.8, 0.3, 0.5, 0.25], dtype=float)
    anchor = 5000.0
    true_amplitude, true_slope = 1.7, -1.15
    curves = _ppxf_forward(
        model.templates, x, x, true_dv, true_sigma, model.velscale
    )
    stellar_flux = true_coefficients @ curves
    flux = stellar_flux + true_amplitude * (x / anchor) ** true_slope

    mask = np.ones(x.size, dtype=bool)
    mask[220:270] = False
    mask[1200:1240] = False
    observed = flux.copy()
    observed[~mask] = np.nan  # ignored because invalid pixels are masked

    result = fit_stellar_sps(
        model, x, observed, mask=mask,
        noise=np.full(x.size, 2.0e-3), powerlaw=True,
        powerlaw_anchor=anchor, fit_powerlaw_slope=True, update_model=True,
        bounds={"dv": (-500.0, 500.0), "sigma": (20.0, 400.0)},
    )

    assert result.success, result.message
    assert result.fit_slope is True
    assert np.allclose(result.dv, true_dv, rtol=0.0, atol=1e-5)
    assert np.allclose(result.sigma, true_sigma, rtol=0.0, atol=1e-5)
    assert np.allclose(result.slope, true_slope, rtol=0.0, atol=1e-5)
    assert np.allclose(result.powerlaw_amplitude, true_amplitude,
                       rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(
        result.template_coefficients, true_coefficients, rtol=1e-6, atol=1e-6
    )
    assert _relative_deviation(result.best_fit, flux) < 1e-9
    assert result.dof == int(mask.sum()) - 3 - true_coefficients.size - 1
    assert result.chi2 < 1e-10 and result.reduced_chi2 < 1e-10

    # Native model stores the stellar part; the power law stays additive.
    assert np.isclose(float(model.dv), result.dv)
    assert np.isclose(float(model.sigma), result.sigma)
    for i, coefficient in enumerate(result.template_coefficients):
        assert np.isclose(float(getattr(model, f"amp_{i}")), coefficient)
    assert _relative_deviation(np.asarray(model(x)), stellar_flux) < 1e-9


def test_fit_with_external_variable_lsf_and_scalar_noise(synthetic_model):
    model = synthetic_model
    x = np.asarray(model.template_wave, dtype=float)
    true_dv, true_sigma = -31.0, 121.0
    true_coefficients = np.array([0.8, 0.3, 0.5, 0.25], dtype=float)
    lsf = jxm.convolve_lsf_var(
        model, x, (np.array([x[0], x[-1]]), np.array([600.0, 1000.0]))
    )
    lsf.prepare(x)
    base_curves = _ppxf_forward(
        model.templates, x, x, true_dv, true_sigma, model.velscale
    )
    curves = np.asarray(
        jax.vmap(lambda row: lsf._smooth(row, jnp.asarray(x)))(
            jnp.asarray(base_curves)
        ),
        dtype=float,
    )
    flux = true_coefficients @ curves

    result = fit_stellar_sps(
        model, x, flux, noise=2.0e-3, powerlaw=False, lsf=lsf,
        update_model=False, bounds={"dv": (-500.0, 500.0), "sigma": (20.0, 400.0)},
    )

    assert result.success, result.message
    assert result.lsf_applied is True
    assert np.allclose(result.dv, true_dv, rtol=0.0, atol=1e-5)
    assert np.allclose(result.sigma, true_sigma, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(
        result.template_coefficients, true_coefficients, rtol=1e-6, atol=1e-6
    )
    assert _relative_deviation(result.best_fit, flux) < 1e-9


def test_fit_input_validation(synthetic_model):
    model = synthetic_model
    x = np.asarray(model.template_wave, dtype=float)
    flux = np.ones(x.size)
    bad = flux.copy()
    bad[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_stellar_sps(model, x, bad, powerlaw=False)

    model.set_fixed("amp_0", True)
    with pytest.raises(ValueError, match="fixed or tied"):
        fit_stellar_sps(model, x, flux, powerlaw=False)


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
        amplitude=0.3, x_0=5500.0, alpha=1.1,
        fixed={"x_0": True}, name="continuum",
    )
    line = jxm.Line_Gaussian(
        amplitude=0.2, dv=0.0, sigma=200.0, wavec=5000.0, name="line"
    )
    compound = model + continuum + line
    compound.prepare(x)
    compound_theta = np.asarray(compound.get_free_params(), dtype=float)

    def compound_loss(vector):
        return jnp.mean((compound.flux(x, vector) - target) ** 2)

    value, grad = jax.jit(jax.value_and_grad(compound_loss))(
        jnp.asarray(compound_theta)
    )
    assert np.isfinite(value) and np.all(np.isfinite(grad))
    _assert_gradients_match_fd(compound_loss, compound_theta)


def test_gapped_and_irregular_grids_and_gradients(synthetic_model):
    model = synthetic_model
    x = np.asarray(model.template_wave, dtype=float)
    dv, sigma = -41.0, 165.0
    full = np.asarray(model.design_matrix(x, dv, sigma), dtype=float)

    indices = np.concatenate((
        np.arange(200, 450), np.arange(600, 900), np.arange(1100, 1400)
    ))
    x_gapped = x[indices]
    gapped = np.asarray(model.design_matrix(x_gapped, dv, sigma), dtype=float)
    assert gapped.shape == (model.n_templates, indices.size)
    assert _relative_deviation(gapped, full[:, indices]) < 1e-8

    weights = np.sin(np.linspace(0.3, 8.7, x_gapped.size))
    weights /= np.max(np.abs(weights))

    def gapped_scalar(kinematics):
        matrix = model.design_matrix(
            x_gapped, kinematics[0], kinematics[1]
        )
        return jnp.sum(matrix * weights[None, :])

    kinematics = np.array([-17.0, 155.0], dtype=float)
    jit_grad = np.asarray(
        jax.jit(jax.grad(gapped_scalar))(jnp.asarray(kinematics)), dtype=float
    )
    fd_grad = _central_difference(gapped_scalar, kinematics)
    assert np.all(np.isfinite(jit_grad))
    np.testing.assert_allclose(jit_grad, fd_grad, rtol=1e-4, atol=1e-5)

    x_irregular = np.linspace(x[100], x[1200], 333)
    irregular = np.asarray(model.design_matrix(x_irregular, dv, sigma))
    expected_irregular = np.vstack(
        [np.interp(x_irregular, x, row) for row in full]
    )
    assert irregular.shape == (model.n_templates, x_irregular.size)
    assert _relative_deviation(irregular, expected_irregular) < 1e-9

    outside = np.array([x[0] * 0.99, x[-1] * 1.01])
    assert np.array_equal(
        np.asarray(model.design_matrix(outside, dv, sigma)),
        np.zeros((model.n_templates, outside.size)),
    )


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
    np.testing.assert_allclose(
        restored.templates, model.templates, rtol=0.0, atol=1e-15
    )
    np.testing.assert_allclose(
        restored.template_wave, model.template_wave, rtol=0.0, atol=1e-12
    )
    assert _relative_deviation(
        np.asarray(restored.design_matrix(x, 41.5, 123.0)),
        np.asarray(model.design_matrix(x, 41.5, 123.0)),
    ) < 1e-9

    continuum = jxm.PowerLaw1D(
        amplitude=0.3, x_0=5500.0, alpha=1.1,
        fixed={"x_0": True}, name="continuum",
    )
    compound = model + continuum
    compound.prepare(x)
    theta = np.asarray(compound.get_free_params(), dtype=float)
    compound_tree, compound_arrays = serialize_jax_model_tree(compound)
    compound_tree = json.loads(json.dumps(compound_tree, allow_nan=False))
    restored_compound = deserialize_jax_model_tree(
        compound_tree, compound_arrays, wave=x
    )
    assert tuple(restored_compound.free_param_names) == tuple(
        compound.free_param_names
    )
    assert _relative_deviation(
        np.asarray(restored_compound.flux(x, theta)),
        np.asarray(compound.flux(x, theta)),
    ) < 1e-9
