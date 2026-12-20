"""Direct variable-projection fitting for the JAX ``StellarSPS`` model.

Only ``dv``, ``sigma`` and an optional slope are nonlinear; template and
5000 A power-law amplitudes are non-negative NNLS.  The power law is
``amplitude * (x / 5000 A) ** slope``, equivalently
``PowerLaw1D(amplitude=A, x_0=5000, alpha=-slope)``; positive slope rises
toward red.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares, nnls

from .convolution import JaxConvolvedModel, JaxVariableConvolvedModel
from .stellar_sps import StellarSPS

__all__ = ["StellarSPSFitResult", "fit_stellar_sps"]


@dataclass
class StellarSPSFitResult:
    """Fitted parameters and diagnostics; ``best_fit`` includes the power law.

    ``model(x)`` gives the stellar component; ``chi2`` is the weighted
    residual sum and ``dof`` counts active NNLS amplitudes.
    """

    model: StellarSPS
    dv: float
    sigma: float
    slope: Optional[float]
    template_coefficients: np.ndarray
    powerlaw_amplitude: Optional[float]
    best_fit: np.ndarray
    residuals: np.ndarray
    success: bool
    message: str
    nfev: int
    chi2: float
    dof: int
    reduced_chi2: float
    fit_slope: bool
    lsf_applied: bool


def fit_stellar_sps(
    model: StellarSPS,
    x,
    flux,
    mask=None,
    noise=None,
    *,
    dv0: Optional[float] = None,
    sigma0: Optional[float] = None,
    slope0: Optional[float] = None,
    powerlaw: bool = True,
    powerlaw_anchor: float = 5000.0,
    fit_powerlaw_slope: bool = True,
    bounds: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
    lsf=None,
    update_model: bool = True,
    max_nfev: Optional[int] = None,
) -> StellarSPSFitResult:
    """Fit a ``StellarSPS`` model directly with bounded variable projection.

    ``x``/``flux`` are Angstrom/flux on the full grid; ``mask`` selects fitted
    pixels and ``noise`` is an optional one-sigma array (scalar allowed).
    ``powerlaw`` adds a non-negative 5000 A component solved by the same NNLS;
    ``fit_powerlaw_slope=False`` holds ``slope0`` fixed. By default the fit uses
    the model's kinematic bounds and a slope range of -5 to 5. ``bounds`` may
    override these limits. A GalSpec LSF around ``model`` passed as ``lsf=`` is
    prepared on the full grid and applied to every template before masking.
    ``max_nfev`` goes to bounded scipy ``trf`` least squares; native ``amp_i``,
    ``dv`` and ``sigma`` are updated when ``update_model=True``.
    """
    x = np.asarray(x, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if x.ndim != 1 or x.size < 2 or flux.shape != x.shape:
        raise ValueError("x and flux must be matching one-dimensional arrays")
    if not np.all(np.isfinite(x)) or x[0] <= 0 or np.any(np.diff(x) <= 0):
        raise ValueError("x must be finite, positive and strictly increasing")
    mask = (np.ones(x.shape, dtype=bool) if mask is None
            else np.asarray(mask, dtype=bool))
    if mask.shape != x.shape or int(mask.sum()) < 3:
        raise ValueError("mask must match x and select at least 3 pixels")
    xm = x[mask]
    if xm[0] < model.template_wave[0] or xm[-1] > model.template_wave[-1]:
        raise ValueError("selected fit wavelengths extend outside the SPS template range")
    if not np.all(np.isfinite(flux[mask])):
        raise ValueError("flux must be finite at fitted pixels")
    if noise is None:
        weights = np.ones(int(mask.sum()))
    else:
        noise_arr = np.asarray(noise, dtype=float)
        if noise_arr.ndim == 0:
            noise_arr = np.full(x.shape, float(noise_arr))
        if noise_arr.shape != x.shape:
            raise ValueError("noise must be a scalar or match x")
        if (not np.all(np.isfinite(noise_arr[mask]))
                or np.any(noise_arr[mask] <= 0)):
            raise ValueError("noise must be finite and positive at fitted pixels")
        weights = 1.0 / noise_arr[mask]

    if powerlaw and (not np.isfinite(powerlaw_anchor) or powerlaw_anchor <= 0):
        raise ValueError("powerlaw_anchor must be positive and finite")
    values = model.param_dict()
    dv0 = float(values["dv"] if dv0 is None else dv0)
    sigma0 = float(values["sigma"] if sigma0 is None else sigma0)
    slope0 = float(0.0 if slope0 is None else slope0)
    fit_slope = bool(powerlaw and fit_powerlaw_slope)
    names = ["dv", "sigma"] + (["slope"] if fit_slope else [])
    for name in ["dv", "sigma"] + [f"amp_{i}" for i in range(model.n_templates)]:
        param = getattr(model, name)
        if param.fixed or param.tied is not None:
            raise ValueError(f"{name} is fixed or tied; free it before fitting")
        if name.startswith("amp_") and tuple(param.bounds) != (0.0, None):
            raise ValueError("NNLS requires amplitude bounds (0, None)")
    lim = {"dv": model.dv.bounds, "sigma": model.sigma.bounds, "slope": (-5., 5.)}
    lim.update(bounds or {})
    if lim["sigma"][0] is None:
        lim["sigma"] = (0., lim["sigma"][1])
    lo = np.array([-np.inf if lim[name][0] is None else lim[name][0] for name in names])
    hi = np.array([np.inf if lim[name][1] is None else lim[name][1] for name in names])
    if not np.all(lo < hi) or lo[1] < 0:
        raise ValueError("bounds need lower < upper and non-negative sigma lower")
    p0 = np.array([dv0, sigma0] + ([slope0] if fit_slope else []))
    p0 = np.clip(p0, lo, hi)

    x_jax = jnp.asarray(x)
    if lsf is None:
        model.prepare(x)
    elif isinstance(lsf, (JaxConvolvedModel, JaxVariableConvolvedModel)) and lsf.inner is model:
        lsf.prepare(x)
    else:
        raise ValueError("lsf must be a GalSpec convolution of model")

    @jax.jit
    def matrix_jit(dv, sigma):
        matrix = model.design_matrix(x_jax, dv, sigma)
        if lsf is not None:
            matrix = jax.vmap(lambda row: lsf._smooth(row, x_jax))(matrix)
        return matrix

    def design(dv, sigma) -> np.ndarray:
        return np.asarray(matrix_jit(dv, sigma), dtype=float)

    y = flux[mask]
    yw = y * weights

    def linear(matrix: np.ndarray, slope: float):
        a = matrix[:, mask].T
        if powerlaw:
            a = np.column_stack((a, (xm / powerlaw_anchor) ** slope))
        aw = a * weights[:, None]
        coeffs, _ = nnls(aw, yw)
        return coeffs, yw - aw @ coeffs

    def unpack(theta):
        slope = float(theta[2]) if fit_slope else slope0
        return float(theta[0]), float(theta[1]), slope

    def residual(theta):
        dv, sigma, slope = unpack(theta)
        return linear(design(dv, sigma), slope)[1]

    opt = least_squares(residual, p0, bounds=(lo, hi), method="trf",
                        jac="2-point", x_scale="jac", max_nfev=max_nfev)
    dv, sigma, slope = unpack(opt.x)
    full = design(dv, sigma)
    coeffs, _ = linear(full, slope)
    amplitudes = coeffs[:model.n_templates]
    pl_amp = float(coeffs[model.n_templates]) if powerlaw else None
    prediction = full.T @ amplitudes
    if powerlaw:
        prediction = prediction + pl_amp * (x / powerlaw_anchor) ** slope
    residuals = flux - prediction
    weighted_residual = residuals[mask] * weights
    chi2 = float(weighted_residual @ weighted_residual)
    n_linear = int(np.count_nonzero(coeffs))
    dof = int(mask.sum()) - len(names) - n_linear
    reduced_chi2 = chi2 / dof if dof > 0 else float("nan")
    if update_model:
        for i, value in enumerate(amplitudes):
            model.set_value(f"amp_{i}", float(value))
        model.set_value("dv", dv)
        model.set_value("sigma", sigma)

    return StellarSPSFitResult(
        model=model,
        dv=dv,
        sigma=sigma,
        slope=slope if powerlaw else None,
        template_coefficients=amplitudes.copy(),
        powerlaw_amplitude=pl_amp,
        best_fit=prediction,
        residuals=residuals,
        success=bool(opt.success),
        message=str(opt.message),
        nfev=int(opt.nfev),
        chi2=chi2,
        dof=dof,
        reduced_chi2=float(reduced_chi2),
        fit_slope=fit_slope,
        lsf_applied=lsf is not None,
    )
