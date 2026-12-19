# Iron Templates (`galspec.iron_template`)

Iron emission template models for AGN spectra in GalSpec.

## Table of Contents

1. [IronTemplate](#irontemplate)
2. [IronTemplate_new](#irontemplate_new)
3. [IronTemplate_tied](#irontemplate_tied)

---

## IronTemplate

Iron emission template from AGN.

```python
galspec.IronTemplate(
    amplitude=1.0,
    stddev=900/2.3548,      # Velocity dispersion (km/s)
    z=0,                    # Redshift
    template_name='park2022'  # 'park2022' or 'boroson1992'
)
```

**Available Templates**:
- `park2022`: Based on Mrk 493 (Park et al. 2022)
- `boroson1992`: Based on I Zw 1 (Boroson & Green 1992)

**Intrinsic Widths**:
- park2022: 800/2.3548 km/s
- boroson1992: 900/2.3548 km/s

**Example**:
```python
iron = galspec.IronTemplate(
    amplitude=0.8,
    stddev=900/2.3548,
    z=0.003,
    template_name='park2022'
)
```

---

## IronTemplate_new

Enhanced iron template with velocity shift parameter.

```python
galspec.IronTemplate_new(
    amplitude=1.0,
    sigma=900/2.3548,       # Velocity dispersion (km/s)
    z=0,                    # Redshift [fixed parameter]
    dv=0,                   # Velocity shift (km/s), bounds: (-2000, 2000)
    template_name='park2022'
)
```

**Advantages**: Can fit iron template velocity offset independently of systemic redshift.

**Example**:
```python
iron_new = galspec.IronTemplate_new(
    amplitude=0.8,
    sigma=900/2.3548,
    z=0,
    dv=-100,                # Free velocity shift
    template_name='park2022'
)
```

---

## IronTemplate_tied

**JAX and native TOML.** For Fe II tied to a broad line, use the same
`n_components` as its `Line_MultiGauss`. Tie `dv_c` and `sigma_c`, then
`amp_w{i}`, `dv_w{i}`, `sigma_w{i}` for every index from 0 through N−2.
That gives `2 + 3*(N-1)` ties. Keep `amplitude` independent and fix `z=0`
on a rest-frame grid. Use the requested anchor consistently. See the
[three-Gaussian Hβ example](../fitting_strategies/example/blue_balmer.toml).

The JAX implementation combines separately smoothed templates with normalized
weights proportional to `1, amp_w0, amp_w1, ...`. These parameters are broad-line
peak ratios. Unequal widths mean these weights differ from integrated line flux
fractions. Each extra shift is `dv_c + dv_w{i}`. Additional smoothing uses
`sqrt(max(sigma**2 - sigma_intr**2, 0))`. Check the intrinsic width floor and
the wavelength support of the loaded template before interpreting the fit.

**Astropy.** Pass a `Line_MultiGauss` object as `kernel` and verify that the
kernel follows the current fitted values after any model copy. `kernel=None`
uses the single `stddev` below and does not link Fe II to Hβ.

```python
galspec.IronTemplate_tied(
    amplitude=1.0,
    stddev=910/2.3548,
    z=0,
    template_name='park2022',
    kernel=None             # Optional: Line_MultiGauss object
)
```

---

**Module**: `galspec.iron_template`
**Source File**: `galspec/iron_template.py`
