"""JAX stellar-population templates from pPXF-format SPS archives.

The templates are read directly from the ``.npz`` archives normally distributed
with pPXF 9.7 (no pPXF installation is required), at their native resolution
(no additional instrumental broadening is applied).  A model is a linear
combination of the age/metallicity templates, shifted by ``dv`` and
Gaussian-broadened by ``sigma``.  Positive ``dv`` reddens the spectrum and
``sigma`` is the Gaussian dispersion in km/s, both on the native logarithmic
wavelength grid.

All templates exposed by :attr:`StellarSPS.templates` are used; the model does
not crop them to the fitted window.  For sampling on the native logarithmic
lattice (including gapped samples, integer-multiple strides, and a fractional
grid origin), the response is the Gaussian FFT response sampled in the
coordinate frame of ``x``.  Other spacings use linear interpolation of the
broadened native-grid templates.  The FFT length is
``2**ceil(log2(max(n_template, n_x)))``.  The native template FFT is computed
once for the default length; an x longer than that padded array recomputes it
for the larger length.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import ls_km
from ..stellar_continuum import log_rebin
from .core import JaxModel, ParamSpec

__all__ = ["StellarSPS"]

_LIBRARY_FILES = {
    "xsl": "spectra_xsl_9.0.npz",
    "emiles": "spectra_emiles_9.0.npz",
    "fsps": "spectra_fsps_9.0.npz",
    "galaxev": "spectra_galaxev_9.0.npz",
}
_LIBRARY_ALIASES = {
    "e-miles": "emiles",
}
_LATTICE_RTOL = 1.0e-5


def _range_pair(value, name: str) -> Optional[Tuple[float, float]]:
    if value is None:
        return None
    try:
        lo, hi = value
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two numeric values") from exc
    if not lo <= hi:
        raise ValueError(f"{name} must be an increasing (min, max) pair, got {value!r}")
    return lo, hi


class StellarSPS(JaxModel):
    """Linear combination of SPS templates with Gaussian kinematics.

    Parameters
    ----------
    library : str, optional
        SPS library: ``'xsl'``, ``'emiles'`` (also ``'e-miles'``), ``'fsps'`` or
        ``'galaxev'``.
    velscale : float, optional
        Logarithmic velocity spacing in km/s of the template grid.  The
        logarithmic pixel spacing is ``velscale / 299792.458``.
    data_dir : path-like, optional
        Directory containing ``spectra_<library>_9.0.npz``, or a direct path to
        an ``.npz`` archive.  The default is ``galspec/data/sps``.
    age_range, metal_range : (min, max), optional
        Inclusive template selection; ages are in Gyr and metallicities in
        [M/H].
    name, fixed, bounds:
        Standard :class:`galspec.jax_models.JaxModel` arguments.
    **kwargs:
        Native parameter overrides: ``amp_0`` ... ``amp_{T-1}`` (default 1,
        lower bound 0), ``dv`` (default 0, bounds -2000..2000 km/s) and
        ``sigma`` (default 100, bounds 0..6000 km/s).

    Attributes
    ----------
    templates : ndarray of shape (n_wave, T)
        The template matrix, with wavelength along rows and templates along
        columns (age axis first, then metallicity).  It is divided by the
        median of its positive rebinned samples before any age/metal selection.
    template_wave : ndarray of shape (n_wave,)
        Rest-frame logarithmic template wavelengths in Angstroms.
    age_grid, metal_grid : ndarray of shape (n_ages, n_metals)
        Selected axes, in the same flattened order as the template columns.
    ages, metals : ndarray
        One-dimensional selected axes.
    norm : ndarray of shape (n_ages, n_metals)
        Per-template normalization factors (the replicated scalar factor).
    fwhm : ndarray of shape (n_wave,)
        Native template FWHM in Angstroms, interpolated from the archive onto
        :attr:`template_wave` for use in an external LSF calculation.

    Notes
    -----
    Layout is column-major in the mathematical sense: ``templates[:, i]`` is the
    curve multiplied by ``amp_i``.  The model has no polynomial continuum or
    power-law; those belong to the fitter.  Samples outside the template
    wavelength range evaluate to zero.
    """

    model_kind = "StellarSPS"

    def __init__(
        self,
        library: str = "xsl",
        velscale: float = 60.0,
        data_dir: Optional[str] = None,
        age_range: Optional[Sequence[float]] = None,
        metal_range: Optional[Sequence[float]] = None,
        name: Optional[str] = None,
        fixed: Optional[Mapping[str, bool]] = None,
        bounds: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
        **kwargs,
    ):
        requested = str(library).strip().lower()
        if not requested:
            raise ValueError("library must be a non-empty name")
        canonical = _LIBRARY_ALIASES.get(requested, requested)
        if canonical not in _LIBRARY_FILES:
            raise ValueError(
                f"unknown SPS library {library!r}; choose from {sorted(_LIBRARY_FILES)}"
            )
        try:
            velscale = float(velscale)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"velscale must be positive, got {velscale!r}") from exc
        if not np.isfinite(velscale) or velscale <= 0:
            raise ValueError(f"velscale must be positive, got {velscale!r}")

        age_range = _range_pair(age_range, "age_range")
        metal_range = _range_pair(metal_range, "metal_range")
        self.library = canonical
        self.velscale = velscale
        self.data_dir = None if data_dir is None else str(data_dir)
        self.age_range = age_range
        self.metal_range = metal_range

        filename = self._resolve_filename()
        required = ("templates", "masses", "ages", "metals", "lam", "fwhm")
        with np.load(filename) as archive:
            missing = [key for key in required if key not in archive.files]
            if missing:
                raise ValueError(
                    f"SPS archive {filename} is missing required fields: {missing}"
                )
            try:
                native = np.asarray(archive["templates"], dtype=float)
                masses = np.asarray(archive["masses"], dtype=float)
                ages = np.asarray(archive["ages"], dtype=float)
                metals = np.asarray(archive["metals"], dtype=float)
                lam_archive = np.asarray(archive["lam"], dtype=float)
                fwhm_archive = np.asarray(archive["fwhm"], dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"SPS archive {filename} contains non-numeric template fields"
                ) from exc

        if native.ndim != 3 or native.shape[0] < 2:
            raise ValueError(
                "expected a (n_wave, n_ages, n_metals) SPS template array"
            )
        n_native, n_ages, n_metals = (int(v) for v in native.shape)
        if lam_archive.shape != (n_native,) or fwhm_archive.shape != (n_native,):
            raise ValueError("archive lam and fwhm must match the template wavelength axis")
        if (not np.all(np.isfinite(lam_archive)) or not np.all(np.diff(lam_archive) > 0)
                or 1.5*lam_archive[0] <= 0.5*lam_archive[1]):
            raise ValueError("archive wavelengths and bin edges must be finite, positive and increasing")
        if not np.all(np.isfinite(fwhm_archive)) or np.any(fwhm_archive < 0):
            raise ValueError("archive fwhm must be finite and nonnegative")
        if ages.ndim != 1 or metals.ndim != 1 or not (ages.size and metals.size):
            raise ValueError("archive ages and metals must be non-empty 1-D arrays")
        if (
            masses.shape != (n_ages, n_metals)
            or ages.size != n_ages
            or metals.size != n_metals
        ):
            raise ValueError(
                "archive ages, metals and masses must match the template population axes"
            )

        # Rebin at native resolution. The scalar normalization is the median of
        # the positive rebinned samples over all ages and metallicities, before
        # any age/metal selection.
        templates, ln_lam_temp = log_rebin(lam_archive, native, velscale=velscale)
        wave = np.exp(ln_lam_temp)
        n_wave = int(templates.shape[0])
        if n_wave < 2 or not np.all(np.diff(wave) > 0):
            raise ValueError("log_rebin returned an invalid template wavelength grid")
        positive = templates[templates > 0]
        if not positive.size or not np.all(np.isfinite(templates)):
            raise ValueError("rebinned templates must be finite and contain positive flux")
        scale = np.median(positive)
        del native, positive
        templates /= scale

        if age_range is not None:
            keep = (age_range[0] <= ages) & (ages <= age_range[1])
            templates = templates[:, keep, :]
            ages = ages[keep]
        if metal_range is not None:
            keep = (metal_range[0] <= metals) & (metals <= metal_range[1])
            templates = templates[:, :, keep]
            metals = metals[keep]
        if not (ages.size and metals.size):
            raise ValueError("the selected age_range/metal_range contains no templates")

        self._n_wave = n_wave
        self.template_wave = wave
        self.templates = templates.reshape(n_wave, -1)
        self.n_templates = int(self.templates.shape[1])
        self.age_grid, self.metal_grid = np.meshgrid(ages, metals, indexing="ij")
        self.ages = ages
        self.metals = metals
        self.norm = np.full((ages.size, metals.size), scale)

        # Native instrumental resolution, for an external variable-LSF wrapper.
        # The archive stores it on the unbinned grid; expose it on lam_temp.
        self.fwhm = np.interp(wave, lam_archive, fwhm_archive)

        self._wave = jnp.asarray(wave)
        self._templates_jax = jnp.asarray(self.templates)
        # pPXF uses the nominal velocity scale for the whole logarithmic grid;
        # using wavelength differences would accumulate a phase error.
        self._dln = velscale / ls_km

        # The common case: x is no longer than the padded template array.
        # Keep this single template rFFT for every call of that shape.
        self._npad = 1 << (n_wave - 1).bit_length()
        self._template_rfft = jnp.fft.rfft(
            self._templates_jax, n=self._npad, axis=0
        )

        specs = [
            ParamSpec(f"amp_{i}", 1.0, bounds=(0.0, None))
            for i in range(self.n_templates)
        ]
        specs.extend([
            ParamSpec("dv", 0.0, bounds=(-2000.0, 2000.0)),
            ParamSpec("sigma", 100.0, bounds=(0.0, 6000.0)),
        ])
        self._param_specs = tuple(specs)
        super().__init__(name=name, fixed=fixed, bounds=bounds, **kwargs)

    @property
    def PARAMS(self) -> Tuple[ParamSpec, ...]:  # type: ignore[override]
        return self._param_specs

    def _resolve_filename(self) -> Path:
        readme = Path(__file__).resolve().parent.parent / "data" / "sps" / "README.md"
        if self.data_dir is not None:
            given = Path(self.data_dir).expanduser()
            if given.is_file():
                return given
            if given.is_dir():
                candidate = given / _LIBRARY_FILES[self.library]
                if candidate.is_file():
                    return candidate
                raise FileNotFoundError(
                    f"SPS archive for {self.library!r} not found at {candidate}; "
                    f"expected {_LIBRARY_FILES[self.library]}. See {readme}."
                )
            raise FileNotFoundError(f"data_dir does not exist: {given}; see {readme}")
        candidate = Path(__file__).resolve().parent.parent / "data" / "sps"
        candidate = candidate / _LIBRARY_FILES[self.library]
        if not candidate.is_file():
            raise FileNotFoundError(
                f"SPS archive for {self.library!r} not found at {candidate}. "
                f"Place the downloaded archive in galspec/data/sps or pass data_dir; "
                f"see {readme}."
            )
        return candidate

    def _curves(self, x, dv, sigma, amplitudes=None):
        """Common JAX evaluation for design_matrix and evaluate."""
        x = jnp.atleast_1d(jnp.asarray(x))
        if x.ndim != 1:
            raise ValueError("x must be a one-dimensional wavelength array")
        n_x = int(x.shape[0])
        if n_x == 0:
            raise ValueError("x must contain at least one wavelength")

        npad = max(self._npad, 1 << (n_x - 1).bit_length())
        if npad == self._npad:
            template_rfft = self._template_rfft
        else:
            template_rfft = jnp.fft.rfft(self._templates_jax, n=npad, axis=0)
        if amplitudes is not None:
            # Linearity lets evaluate combine all columns before the one IRFFT.
            template_rfft = template_rfft @ amplitudes

        sigma_pix = jnp.asarray(sigma) / self.velscale
        # Evaluate the finite FFT response in the order used by pPXF. A
        # nonzero phase scale also gives the continuous limit at sigma=0.
        phase_scale = jnp.where(sigma_pix == 0, 1., sigma_pix)
        nfreq = npad // 2 + 1
        stop = jnp.pi * phase_scale
        frequency = (jnp.arange(nfreq) * (stop / (nfreq - 1))).at[-1].set(stop)
        decay = jnp.where(sigma_pix == 0, 0., -0.5 * frequency**2)
        velocity_pix = jnp.asarray(dv) / self.velscale

        def broadened(origin_pix):
            phase = ((velocity_pix + origin_pix) / phase_scale) * frequency
            kernel = jnp.exp(decay - 1j * phase)
            if amplitudes is None:
                kernel = kernel[:, None]
            return jnp.fft.irfft(template_rfft * kernel, n=npad, axis=0)

        log_x = jnp.log(x)
        inside = (x >= self._wave[0]) & (x <= self._wave[-1])

        def interpolated(_):
            broad = broadened(0.)[: self._n_wave]
            if amplitudes is None:
                out = jax.vmap(
                    lambda curve: jnp.interp(x, self._wave, curve)
                )(broad.T)
                return jnp.where(inside[None, :], out, 0.0)
            out = jnp.interp(x, self._wave, broad)
            return jnp.where(inside, out, 0.0)

        # Same native base spacing, allowing gaps/stride of any integer multiple
        # (>= 1).  Check the coordinates relative to x[0] before subtracting the
        # template origin, so cumulative drift cannot hide in a later gap.
        ratios = jnp.diff(log_x) / self._dln
        rounded_ratios = jnp.round(ratios)
        stride_tol = _LATTICE_RTOL * jnp.maximum(1.0, jnp.abs(rounded_ratios))
        relative = (log_x - log_x[0]) / self._dln
        rounded_indices = jnp.round(relative)
        index_tol = _LATTICE_RTOL * jnp.maximum(1.0, jnp.abs(rounded_indices))
        lattice = (
            jnp.all(ratios > 0.0)
            & jnp.all(rounded_ratios >= 1.0)
            & jnp.all(jnp.abs(ratios - rounded_ratios) <= stride_tol)
            & jnp.all(jnp.abs(relative - rounded_indices) <= index_tol)
        )
        exact_ok = lattice & jnp.all(inside)

        def exact(_):
            # pPXF's vsyst shifts the template origin to x[0] before cropping.
            origin_pix = (ls_km * jnp.log(self._wave[0] / x[0])) / self.velscale
            aligned = broadened(origin_pix)
            indices = rounded_indices.astype(jnp.int32)
            out = jnp.take(aligned, indices, axis=0, mode="clip")
            return out.T if amplitudes is None else out

        # lax.cond executes exactly one sampling branch (and one IRFFT) per call,
        # while keeping the function traceable and jit-able for traced x.
        return jax.lax.cond(exact_ok, exact, interpolated, operand=None)

    def design_matrix(self, x, dv=0.0, sigma=0.0):
        """Broadened template columns in the shape ``(n_template, n_x)``.

        Row ``i`` corresponds to amplitude ``amp_i`` and column ``j`` to
        wavelength ``x[j]``.  The return value is a pure JAX expression and is
        differentiable in ``dv`` and ``sigma``::

            flux = amps @ model.design_matrix(x, dv, sigma)

        No extra normalization is applied.  All exposed template columns are
        used; no x-dependent trimming is performed.  The FFT padding is
        ``2**ceil(log2(max(n_template, n_x)))``.  For a matched pPXF oracle,
        pass the same full template matrix and grid and account for the origin
        with ``vsyst``; the high-level pPXF driver's optional trimming is not
        part of this model.
        """
        return self._curves(x, dv, sigma)

    def evaluate(self, x, p):
        x_arr = jnp.asarray(x)
        scalar = x_arr.ndim == 0
        if scalar:
            x_arr = x_arr[None]
        amps = jnp.stack(
            [jnp.asarray(p[f"amp_{i}"]) for i in range(self.n_templates)]
        )
        flux = self._curves(x_arr, p["dv"], p["sigma"], amplitudes=amps)
        return flux[0] if scalar else flux
