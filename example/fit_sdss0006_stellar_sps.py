#!/usr/bin/env python3
"""Compact pPXF-format stellar-continuum demo for SDSS J0006-0920.

This is the script version of ``develop/ppxf_stellar/wrk_sps_sdss0006.ipynb``.
It deliberately uses GalSpec's native :class:`StellarSPS` model and JNesty;
pPXF is only the format/reference used for the SPS archives and is not a
runtime dependency.

Before running, place ``spectra_xsl_9.0.npz`` in ``galspec/data/sps`` (or pass
``--sps-dir``).  The compact 6-age x 4-metallicity grid is selected before the
fit and gives a small, reproducible demonstration.  Use ``--dry-run`` to
inspect the model and data preparation without launching nested sampling.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=Path(__file__).parent / "data" / "spec-0651-52141-0434.fits",
        help="SDSS spectrum FITS file",
    )
    parser.add_argument("--sps-dir", type=Path, default=None,
                        help="directory containing spectra_xsl_9.0.npz")
    parser.add_argument("--nlive", type=int, default=100)
    parser.add_argument("--dlogz", type=float, default=0.5)
    parser.add_argument("--max-iterations", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true",
                        help="prepare the model and print its dimensions only")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    try:
        from astropy.io import fits
        import extinction
        from galspec import jax_models as jxm
        from galspec import priors
        from galspec.jnesty_fit import JNesty_Fit
        from galspec.utils import vac_to_air
    except ImportError as exc:  # pragma: no cover - depends on local install
        raise SystemExit(
            "This demo needs the JAX extras and astronomy dependencies. "
            "Install with `python -m pip install -e '.[jax]'` and install "
            "JNesty separately."
        ) from exc

    if not args.data.is_file():
        raise SystemExit(f"SDSS data file not found: {args.data}")

    with fits.open(args.data) as hdul:
        table = hdul[1].data
        flux = np.asarray(table["flux"], dtype=float)
        ivar = np.asarray(table["ivar"], dtype=float)
        wdisp = np.asarray(table["wdisp"], dtype=float)
        coeff1 = float(hdul[0].header["COEFF1"])
        loglam = np.asarray(table["loglam"], dtype=float)
        origin = float(np.median(loglam - coeff1 * np.arange(loglam.size)))

    wave_obs = 10.0 ** (origin + coeff1 * np.arange(flux.size))
    error = np.full_like(flux, np.inf)
    good = ivar > 0
    error[good] = 1.0 / np.sqrt(ivar[good])
    zred, av = 0.069907, 0.105
    dered = 10.0 ** (0.4 * extinction.ccm89(wave_obs, av, r_v=3.1))
    flux *= dered
    error *= dered
    wave = wave_obs / (1.0 + zred)

    windows = ((3900, 4060), (4170, 4260), (4430, 4770),
               (5080, 5550), (6050, 6200), (6890, 7010))
    mask = np.zeros(wave.size, dtype=bool)
    for lo, hi in windows:
        mask |= (wave >= lo) & (wave <= hi)
    mask &= np.isfinite(flux) & np.isfinite(error) & (error > 0)

    library = "xsl"
    coordinate_scale = float(np.median(vac_to_air(wave) / wave))
    wave_model = wave * coordinate_scale
    velscale = 299792.458 * np.log(10.0) * coeff1
    sps = jxm.StellarSPS(library=library, velscale=velscale,
                         data_dir=args.sps_dir, name="Stars")

    target_ages = (0.1, 0.25118864, 0.63095734, 1.58489319, 3.98107171, 10.0)
    target_metals = (-1.0, -0.6, 0.0, 0.2)
    age_idx = [int(np.argmin(abs(sps.ages - value))) for value in target_ages]
    metal_idx = [int(np.argmin(abs(sps.metals - value))) for value in target_metals]
    fixed = {}
    for i in range(sps.ages.size):
        for j in range(sps.metals.size):
            fixed[f"amp_{i * sps.metals.size + j}"] = not (i in age_idx and j in metal_idx)
    sps = jxm.StellarSPS(library=library, velscale=velscale,
                         data_dir=args.sps_dir, fixed=fixed, name="Stars")
    for name in sps.free_param_names:
        if name.startswith("amp_"):
            sps.set_prior(name, priors.LogUniform(1e-4, 100.0))
        elif name == "dv":
            sps.set_prior(name, priors.Uniform(-200.0, 200.0))
        elif name == "sigma":
            sps.set_prior(name, priors.Uniform(20.0, 300.0))

    continuum = jxm.PowerLaw1D(amplitude=18.0, x_0=5000.0, alpha=-0.5,
                               fixed={"x_0": True},
                               bounds={"amplitude": (0.0, None)}, name="PowerLaw")
    continuum.set_prior("amplitude", priors.Uniform(0.0, 20.0))
    continuum.set_prior("alpha", priors.Uniform(-2.0, 2.0))

    # Match the SDSS LSF after removing the template's native resolution.
    valid = np.isfinite(wdisp) & (wdisp > 0)
    wdisp = np.interp(np.arange(wave.size), np.flatnonzero(valid), wdisp[valid])
    fwhm_sdss = 2.3548 * wdisp * np.gradient(wave_model)
    fwhm_template = np.interp(wave_model, sps.template_wave, sps.fwhm)
    fwhm_diff = np.sqrt(np.clip(fwhm_sdss**2 - fwhm_template**2, 0.0, None))
    resolving_power = np.full_like(wave_model, 1e30)
    np.divide(wave_model, fwhm_diff, out=resolving_power, where=fwhm_diff > 0)
    stars_lsf = jxm.JaxVariableConvolvedModel(
        sps, wave_model, (wave_model, resolving_power), name="SDSS LSF"
    )
    model = stars_lsf + continuum
    print(f"data pixels={wave.size}, continuum pixels={mask.sum()}, "
          f"free parameters={len(model.free_param_names)}")
    print("compact grid: 6 ages x 4 metallicities; pPXF is not imported")
    if args.dry_run:
        return

    fit = JNesty_Fit(model, wave_model, flux, error, mask=mask,
                     nlive=args.nlive, bound="multi", device="auto")
    start = time.perf_counter()
    fit.fit(progress=False, dlogz=args.dlogz, max_iterations=args.max_iterations)
    summary = fit.summary()
    print(f"runtime={time.perf_counter() - start:.1f}s, converged={summary['converged']}, "
          f"logZ={fit.log_evidence:.3f} +/- {fit.log_evidence_err:.3f}")
    best = fit.get_best_fit()[2]
    prediction = np.asarray(model.flux(wave_model, best))
    rms = np.sqrt(np.mean((flux[mask] - prediction[mask]) ** 2))
    names = model.free_param_names
    dv = best[names.index("Stars.dv")]
    sigma = best[names.index("Stars.sigma")]
    print(f"best-sample continuum RMS={rms:.4g}; stellar dv={dv:.2f} km/s, "
          f"sigma={sigma:.2f} km/s")


if __name__ == "__main__":
    main()
