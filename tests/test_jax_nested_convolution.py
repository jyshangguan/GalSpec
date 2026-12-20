"""Regression tests for selective convolution inside compound models.

Real spectra often contain several independently broadened groups of
components.  For example, the Halpha/N II and Hbeta/[O III] regions can see
different instrumental resolutions, while a broad continuum and an unrelated
line must not be smoothed at all.  Each block therefore has to be evaluated
as a whole and smoothed once, without flattening or reordering its physical
leaves.

Run with::

    python -m pytest tests/test_jax_nested_convolution.py -v
    python tests/test_jax_nested_convolution.py        # standalone, no pytest
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("GALSPEC_JAX_X64", "1")

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "develop" / "dev_jax"))

import galspec                                                    # noqa: E402
from astropy.modeling import models as amodels                    # noqa: E402
from galspec import jax_models as jxm                             # noqa: E402
from galspec.jax_models.convolution import (                      # noqa: E402
    convolve_lsf,
    convolve_lsf_var,
)
from galspec.jnesty_fit import JNesty_Fit                         # noqa: E402
from galspec.jnesty_fit_io import (                               # noqa: E402
    load_jnesty_fit_from_fits,
    save_jnesty_fit_to_fits,
)

# A uniform grid: the fixed LSF wrapper requires it, and the variable wrapper
# freezes one wavelength-dependent kernel per pixel for this same grid.
WAVE = np.linspace(4400.0, 6800.0, 1201)
RES_WAVE = np.array([4400.0, 5600.0, 6800.0])
RES_R = np.array([500.0, 1000.0, 1800.0])
RESOLVING_POWER = 1200.0
RTOL = 1e-8

NAMES = ("Halpha", "NII", "Hbeta", "OIII", "Continuum", "HeI")
PARAM_NAMES = (
    "amp_c_0", "dv_c_0", "sigma_c_0", "wavec_0",
    "amp_c_1", "dv_c_1", "sigma_c_1", "wavec_1",
    "amp_c_2", "dv_c_2", "sigma_c_2", "wavec_2",
    "amplitude_3", "dv_3", "sigma_3", "wavec_3",
    "amplitude_4", "x_0_4", "alpha_4",
    "amplitude_5", "dv_5", "sigma_5", "wavec_5",
)
FREE_NAMES = (
    "amp_c_0", "dv_c_0", "sigma_c_0",
    "amp_c_1", "sigma_c_1",
    "amp_c_2", "dv_c_2", "sigma_c_2",
    "dv_3", "sigma_3",
    "amplitude_4", "alpha_4",
    "dv_5", "sigma_5",
)


def _rel_diff(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = max(np.max(np.abs(a)), np.max(np.abs(b)), 1e-30)
    return float(np.max(np.abs(a - b)) / scale)


def _build_nested_model():
    """Two differently broadened compound blocks and two bare leaves.

    N II lives in the fixed-LSF block and ties its velocity shift to Hbeta in
    the variable-LSF block.  That across-block reference is the part that a
    flat list of leaves cannot see.  The continuum and He I are deliberately
    outside both wrappers: their flux must not be smoothed.
    """
    halpha = jxm.Line_MultiGauss(
        n_components=1, amp_c=1.2, dv_c=25.0, sigma_c=280.0,
        wavec=6563.0, name="Halpha")
    nii = jxm.Line_MultiGauss(
        n_components=1, amp_c=0.4, dv_c=25.0, sigma_c=190.0,
        wavec=6583.0, name="NII")
    hbeta = jxm.Line_MultiGauss(
        n_components=1, amp_c=0.8, dv_c=-25.0, sigma_c=260.0,
        wavec=4861.0, name="Hbeta")
    oiii = jxm.Line_Gaussian(
        amplitude=0.45, dv=10.0, sigma=170.0, wavec=5007.0,
        fixed={"amplitude": True}, name="OIII")
    continuum = jxm.PowerLaw1D(
        amplitude=1.1, x_0=5500.0, alpha=1.2,
        fixed={"x_0": True}, name="Continuum")
    hei = jxm.Line_Gaussian(
        amplitude=0.22, dv=-15.0, sigma=150.0, wavec=5876.0,
        fixed={"amplitude": True}, name="HeI")

    # The reference is in the *other* convolution block.
    nii.dv_c.tied = jxm.tie.tie_MultiGauss_dv_c("Hbeta")

    fixed_block = convolve_lsf(
        halpha + nii, 6563.0, RESOLVING_POWER, name="Halpha_NII_LSF")
    variable_block = convolve_lsf_var(
        hbeta + oiii, WAVE, (RES_WAVE, RES_R), name="Hbeta_OIII_LSF")
    return fixed_block + variable_block + continuum + hei


def _theta_variants(model):
    """Several points along one compiled function; Hbeta drives the N II tie."""
    index = {name: i for i, name in enumerate(model.free_param_names)}
    theta0 = np.asarray(model.get_free_params(), dtype=float)
    theta1 = theta0.copy()
    theta1[index["dv_c_0"]] += 40.0
    theta1[index["amp_c_2"]] *= 1.25
    theta1[index["dv_c_2"]] += 90.0
    theta1[index["dv_3"]] -= 25.0
    theta1[index["amplitude_4"]] *= 0.85
    theta1[index["alpha_4"]] -= 0.15
    theta1[index["dv_5"]] += 35.0
    theta2 = theta0.copy()
    theta2[index["sigma_c_0"]] += 45.0
    theta2[index["amp_c_2"]] *= 0.7
    theta2[index["dv_c_2"]] -= 70.0
    theta2[index["sigma_3"]] += 30.0
    theta2[index["alpha_4"]] += 0.1
    theta2[index["sigma_5"]] -= 20.0
    return (theta0, theta1, theta2)


def _manual_block_flux(theta) -> np.ndarray:
    """Expected flux from CPU leaves, smoothed once per block.

    This deliberately does not call the JAX model's evaluation or parameter
    resolution.  In particular, N II receives the Hbeta velocity shift
    explicitly, so a stale or wrongly scoped tie cannot hide behind the
    reference implementation.
    """
    theta = np.asarray(theta, dtype=float)
    amp_ha, dv_ha, sigma_ha = theta[0:3]
    amp_nii, sigma_nii = theta[3:5]
    amp_hb, dv_hb, sigma_hb = theta[5:8]
    dv_oiii, sigma_oiii = theta[8:10]
    amp_cont, alpha_cont = theta[10:12]
    dv_hei, sigma_hei = theta[12:14]

    cpu_ha = galspec.Line_MultiGauss(
        n_components=1, amp_c=amp_ha, dv_c=dv_ha, sigma_c=sigma_ha,
        wavec=6563.0, name="Halpha")
    cpu_nii = galspec.Line_MultiGauss(
        n_components=1, amp_c=amp_nii, dv_c=dv_hb, sigma_c=sigma_nii,
        wavec=6583.0, name="NII")
    fixed_block = galspec.convolve_lsf(
        cpu_ha + cpu_nii, wavec=6563.0, resolving_power=RESOLVING_POWER)

    cpu_hb = galspec.Line_MultiGauss(
        n_components=1, amp_c=amp_hb, dv_c=dv_hb, sigma_c=sigma_hb,
        wavec=4861.0, name="Hbeta")
    cpu_oiii = galspec.Line_Gaussian(
        amplitude=0.45, dv=dv_oiii, sigma=sigma_oiii,
        wavec=5007.0, name="OIII")
    variable_block = galspec.convolve_lsf_var(
        cpu_hb + cpu_oiii, wavec=WAVE, resolution_data=(RES_WAVE, RES_R))

    continuum = amodels.PowerLaw1D(
        amplitude=amp_cont, x_0=5500.0, alpha=alpha_cont, name="Continuum")
    hei = galspec.Line_Gaussian(
        amplitude=0.22, dv=dv_hei, sigma=sigma_hei, wavec=5876.0, name="HeI")
    return (fixed_block(WAVE) + variable_block(WAVE)
            + continuum(WAVE) + hei(WAVE))


def _assert_value_error(call, label):
    try:
        call()
    except ValueError:
        return
    raise AssertionError(f"{label} should have raised ValueError")


def test_selective_blocks_jit_names_and_ties():
    """Physical names survive, and JIT resolves a varying cross-block tie."""
    model = _build_nested_model()
    model.prepare(WAVE)

    assert tuple(model.submodel_names) == NAMES
    assert tuple(leaf.name for leaf in model.leaves) == NAMES
    assert len(model) == len(NAMES)
    assert tuple(model[name].name for name in NAMES) == NAMES
    assert tuple(model.param_names) == PARAM_NAMES
    assert tuple(model.free_param_names) == FREE_NAMES
    assert tuple(model.qualified_param_names) == tuple(
        f"{leaf}.{param}" for leaf in NAMES
        for param in {
            "Halpha": ("amp_c", "dv_c", "sigma_c", "wavec"),
            "NII": ("amp_c", "dv_c", "sigma_c", "wavec"),
            "Hbeta": ("amp_c", "dv_c", "sigma_c", "wavec"),
            "OIII": ("amplitude", "dv", "sigma", "wavec"),
            "Continuum": ("amplitude", "x_0", "alpha"),
            "HeI": ("amplitude", "dv", "sigma", "wavec"),
        }[leaf])
    assert model["NII"].dv_c.tied is not None
    assert model["Hbeta"].dv_c.tied is None

    thetas = _theta_variants(model)
    batch = np.asarray(model.flux_batch(WAVE, np.asarray(thetas)), dtype=float)
    compiled = jax.jit(lambda theta: model.flux(WAVE, theta))
    results = []
    for i, theta in enumerate(thetas):
        expected = _manual_block_flux(theta)
        got = np.asarray(compiled(theta), dtype=float)
        results.append(got)
        assert _rel_diff(got, expected) < RTOL, (
            f"JIT nested-block flux differs from independent CPU blocks at "
            f"theta {i}: {_rel_diff(got, expected):.2e}")
        assert _rel_diff(batch[i], expected) < RTOL, (
            f"batched nested-block flux differs from independent CPU blocks at "
            f"theta {i}: {_rel_diff(batch[i], expected):.2e}")

    # Changing Hbeta's dv must materially change the model through the N II tie.
    assert _rel_diff(results[0], results[1]) > 1e-3
    assert _rel_diff(results[0], results[2]) > 1e-3
    print("  nested fixed + variable blocks: 14-parameter JIT parity at 3 points")


def test_nested_convolution_copy_and_ownership():
    """copy() clones both wrapped expressions without sharing live state."""
    model = _build_nested_model()
    model.prepare(WAVE)
    theta0 = np.asarray(model.get_free_params(), dtype=float)
    model.set_free_params(theta0)
    expected = np.asarray(model.flux(WAVE, theta0), dtype=float)
    tied_before = float(model["NII"].dv_c.value)
    assert abs(tied_before - float(model["Hbeta"].dv_c.value)) < 1e-12

    clone = model.copy()
    clone.prepare(WAVE)
    assert clone is not model
    assert tuple(clone.submodel_names) == NAMES
    assert tuple(clone.param_names) == PARAM_NAMES
    assert _rel_diff(clone.flux(WAVE, theta0), expected) < 1e-12
    for name in model.param_names:
        original, copied = model.spec(name), clone.spec(name)
        assert original.fixed == copied.fixed, name
        assert original.bounds == copied.bounds, name
    assert clone["NII"].dv_c.tied is not None

    index = {name: i for i, name in enumerate(model.free_param_names)}
    theta1 = theta0.copy()
    theta1[index["dv_c_2"]] += 110.0
    clone.set_free_params(theta1)
    assert abs(float(clone["NII"].dv_c.value) - theta1[index["dv_c_2"]]) < 1e-12
    assert abs(float(model["NII"].dv_c.value) - tied_before) < 1e-12
    assert _rel_diff(model.flux(WAVE, theta0), expected) < 1e-12
    assert _rel_diff(clone.flux(WAVE, theta1), _manual_block_flux(theta1)) < RTOL

    # A convolution wrapper around a compound is still a valid root model,
    # with the original inner expression and naming intact.
    root_ha = jxm.Line_Gaussian(
        amplitude=1.0, dv=20.0, sigma=200.0, wavec=6563.0, name="root_ha")
    root_nii = jxm.Line_Gaussian(
        amplitude=0.3, dv=20.0, sigma=150.0, wavec=6583.0, name="root_nii")
    legacy = convolve_lsf(
        root_ha + root_nii, 6563.0, RESOLVING_POWER, name="legacy_root")
    legacy.prepare(WAVE)
    assert tuple(legacy.inner.submodel_names) == ("root_ha", "root_nii")
    cpu_root = (
        galspec.Line_Gaussian(
            amplitude=1.0, dv=20.0, sigma=200.0, wavec=6563.0, name="root_ha")
        + galspec.Line_Gaussian(
            amplitude=0.3, dv=20.0, sigma=150.0, wavec=6583.0, name="root_nii")
    )
    cpu_legacy = galspec.convolve_lsf(
        cpu_root, wavec=6563.0, resolving_power=RESOLVING_POWER)
    assert _rel_diff(legacy(WAVE), cpu_legacy(WAVE)) < RTOL

    # Existing ownership rules still reject duplicate instances, duplicate
    # names, and a leaf borrowed from an unrelated wrapped block.
    solo = jxm.Const1D(amplitude=1.0, name="solo")
    _assert_value_error(lambda: solo + solo, "same leaf instance twice")
    first = jxm.Const1D(amplitude=1.0, name="same_name")
    second = jxm.Const1D(amplitude=2.0, name="same_name")
    _assert_value_error(lambda: first + second, "duplicate submodel name")
    adopted_a = jxm.Const1D(amplitude=1.0, name="adopted_a")
    adopted_b = jxm.Const1D(amplitude=2.0, name="adopted_b")
    _ = convolve_lsf(adopted_a + adopted_b, 6563.0, RESOLVING_POWER)
    outsider = jxm.Const1D(amplitude=3.0, name="outsider")
    _assert_value_error(lambda: adopted_a + outsider, "borrowed wrapped leaf")
    print("  copy independence, legacy root evaluation, and ownership checks")


def test_nested_convolution_fits_roundtrip_without_sampling():
    """The JNesty FITS fixture saves and reloads both convolution blocks."""
    model = _build_nested_model()
    model.prepare(WAVE)
    theta0 = np.asarray(model.get_free_params(), dtype=float)
    flux = np.asarray(model.flux(WAVE, theta0), dtype=float)
    error = np.full(WAVE.shape, 0.01)

    # Construct the real JNesty object (including prepared frozen kernels) but
    # never call fit(): the synthetic arrays are enough to exercise model I/O.
    fit = JNesty_Fit(model, WAVE, flux, error, nlive=24, device="cpu",
                     verbose=False)
    fit.samples_equal_weight = np.vstack((theta0, theta0))
    fit.results = {
        "samples": np.vstack((theta0, theta0)),
        "samples_u": np.full((2, theta0.size), 0.5),
        "logl": np.array([-1.0, -1.0]),
        "logwt": np.log(np.array([0.5, 0.5])),
        "logvol": np.array([-1.0, -1.0]),
    }
    fit.log_evidence = 0.5
    fit.log_evidence_err = 0.1
    fit.n_iterations = 1
    fit.ncall = 2
    fit.theta_best = theta0.copy()
    fit.runtime_seconds = 0.0

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "nested_convolution.fits")
        save_jnesty_fit_to_fits(fit, path)
        assert os.path.getsize(path) > 10_000
        loaded = load_jnesty_fit_from_fits(path)

    assert list(loaded.param_names) == list(fit.param_names)
    assert list(loaded.full_param_names) == list(fit.full_param_names)
    assert np.allclose(np.asarray(loaded.param_bounds),
                       np.asarray(fit.param_bounds))
    assert np.allclose(loaded.samples_equal_weight, fit.samples_equal_weight)
    assert tuple(loaded.model.submodel_names) == NAMES
    assert tuple(loaded.model.param_names) == PARAM_NAMES
    assert tuple(loaded.model.free_param_names) == FREE_NAMES
    assert loaded.model["NII"].dv_c.tied is not None
    for name in model.param_names:
        original, restored = model.spec(name), loaded.model.spec(name)
        assert original.fixed == restored.fixed, name
        assert original.bounds == restored.bounds, name

    thetas = _theta_variants(model)
    compiled_loaded = jax.jit(lambda theta: loaded.model.flux(WAVE, theta))
    for i, theta in enumerate(thetas):
        expected = _manual_block_flux(theta)
        difference = _rel_diff(np.asarray(compiled_loaded(theta), dtype=float),
                               expected)
        assert difference < RTOL, (
            f"reloaded nested-block flux differs from independent CPU blocks "
            f"at theta {i}: {difference:.2e}")
        assert _rel_diff(loaded.model.flux(WAVE, theta),
                         model.flux(WAVE, theta)) < 1e-12
    print("  JNesty FITS roundtrip: physical names, ties, and variable kernels intact")


def main() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = 0
    for name, test in tests:
        try:
            print(f"[run ] {name}")
            test()
            print(f"[ ok ] {name}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures += 1
            import traceback
            print(f"[FAIL] {name}: {exc}")
            traceback.print_exc()
    print()
    print(f"{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
