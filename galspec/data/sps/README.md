# Stellar population synthesis templates

Download the desired `.npz` archives and place them in this directory. `StellarSPS` loads the selected library from here by default. For an installation where the package directory is read-only, store the files in a writable directory and pass its path as `data_dir`. [Download the SPS archives from Google Drive](https://drive.google.com/drive/folders/1l9Fh6LiRslw5ayzIKMJXQ283_FbGlJi7?usp=sharing).

| `library` | Filename | Population synthesis reference |
| --- | --- | --- |
| `xsl` | `spectra_xsl_9.0.npz` | [Verro et al. (2022)](https://ui.adsabs.harvard.edu/abs/2022A%26A...661A..50V), PARSEC/COLIBRI isochrones |
| `emiles` | `spectra_emiles_9.0.npz` | [Vazdekis et al. (2016)](https://ui.adsabs.harvard.edu/abs/2016MNRAS.463.3409V), Padova isochrones |
| `fsps` | `spectra_fsps_9.0.npz` | [Conroy et al. (2009)](https://ui.adsabs.harvard.edu/abs/2009ApJ...699..486C) and [Conroy et al. (2010)](https://ui.adsabs.harvard.edu/abs/2010ApJ...712..833C), MIST isochrones |
| `galaxev` | `spectra_galaxev_9.0.npz` | [Bruzual & Charlot (2003)](https://ui.adsabs.harvard.edu/abs/2003MNRAS.344.1000B), GALAXEV v2020 and Padova isochrones |

These pPXF grids use a Salpeter IMF. Cite the reference for the selected library and [Cappellari (2023)](https://ui.adsabs.harvard.edu/abs/2023MNRAS.526.3273C) when using pPXF templates in research.

To install the dependencies from a GalSpec checkout, run `python -m pip install -e '.[jax]'`. GalSpec reads the archives directly; pPXF is not required to use the model or run the demo. Install `ppxf==9.7.0` separately if you want to run the reference comparisons in the test suite. The template archives are excluded from Git and package distributions.

Evaluate `StellarSPS` at rest-frame wavelengths in Å using the selected grid’s wavelength convention. In the optical, the supplied Balmer absorption lines are on the air scale in XSL, E-MILES and GALAXEV, and on the vacuum scale in FSPS. `galspec.vac_to_air` converts vacuum wavelengths in Å to air wavelengths in Å. Instrumental matching is a separate step that uses the template’s native resolution and the spectrum’s LSF.

`StellarSPS` is a regular GalSpec JAX component. Compose it with other JAX components, for example `stars + jxm.PowerLaw1D(...)`, and pass the compound model to `JNesty_Fit` to sample their free parameters jointly. Assign priors to the free template coefficients. To keep nested sampling manageable, consider selecting a smaller age and metallicity grid before fitting: the full libraries have 150–387 coefficients. The SDSS notebook gives a worked example with an instrumental LSF and a continuum-window mask.
