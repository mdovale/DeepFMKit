# Fitters

`deepfmkit.fitters` estimates the interferometer parameters from one `RawData`. `DeepFrame.fit` constructs these classes for you. The raw record needs a dataframe column `ch0`, a finite `f_samp > 0`, and a finite `fm > 0`.

Every fitter takes a config dict that contains `n_cycles`, a positive `int`: the number of modulation cycles per output sample. `BaseFitter` raises `ValueError` if `n_cycles` is missing. The buffer length is

```
R = round((f_samp / fm) * n_cycles)
fs = f_samp / R
```

`R` is at least 1. If the record is shorter than `R`, the fitter raises `ValueError` and tells you to lengthen the data or reduce `n`. The message says ``n`` even though the config key is `n_cycles`. If `n_cycles` is not a positive `int`, that same check interpolates a name that is not in scope, so it raises `NameError` instead of `ValueError`.

`DeepFrame.fit` computes a second buffer length with `int(...)` rather than `round(...)` and stores that one on the `FitData`. The two agree when `f_samp / fm` is an integer.

The result is a pandas `DataFrame` with one row per full buffer. Columns common to all three fitters are `amp`, `m`, `phi`, `psi`, `dc`, `ssq`, and `fitok`. `DeepFrame` later adds `tau` in seconds. Units: `m`, `phi`, and `psi` are radians. `amp` and `dc` are in the units of the voltage model. `ssq` is the sum of squared I/Q residuals for NLS, and it is 0 for both Kalman filters. `fitok` is the NLS status code, and it is 1 for both Kalman filters.

## StandardNLS

Frequency-domain non-linear least squares, one buffer at a time. The harmonic model and the status codes are in [nls.md](nls.md).

Constructor config, besides `n_cycles`:

| Key | Default | Role |
|-----|---------|------|
| `n_harmonics` | `10` | Harmonics 1 through N passed to `fit` |
| `fit_params` | `["amp", "m", "phi", "psi"]` | Names that are free. Any other name in `ALL_PARAMS` stays at `DEFAULT_GUESS` |
| `init_psi_method` | `None` | `"scan"` or `"minimize"` before the first buffer. Anything else, including an unknown string, uses `psi = 0` |

`fit` reads those three values from the constructor config. Passing `fit_params` or `n_harmonics` only as a `fit()` keyword does not replace them. `DeepFrame.fit` puts those keywords into the config, which is why `frame.fit(..., fit_params=["amp", "phi"], n_harmonics=12)` works.

`fit(main_raw, parallel=True, n_cores=None, skip_dc=False, init_a=1.6, init_m=6.0, init_phi=0.0, init_psi=0.0)` returns the dataframe.

`parallel=True` fits buffer 0 in the current process, then splits the rest across a pool. `n_cores` defaults to `os.cpu_count()`, then is capped at `n_buf - 1` when there is more than one buffer. A single buffer returns that one row and does not start a pool. `parallel=False` walks the buffers in order and uses each result as the next initial guess. `Experiment` forces `parallel=False` for this fitter.

`init_psi_method="scan"` evaluates 20 values of `psi` on `[0, 2*pi)` on the first buffer and keeps the smallest sum of squares. `"minimize"` evaluates four coarse values, then runs a bounded scalar minimization in a window of ±1 rad around the best one. Both require `"psi"` to be one of `fit_params`. The search itself fits all four parameters.

`skip_dc=False` sets `dc` from `mean_filter(..., method="bessel")` using the fitted `amp`, `m`, and `phi`. `skip_dc=True` sets `dc` to 0. On the ideal signal with visibility 1, the Bessel estimate returns `laser.amp`.

`fitok` is 0 when the first attempt is under the sum-of-squares threshold, 1 when the grid-search retry is, and 2 when the fit stays above it. See [nls.md](nls.md).

```python
import deepfmkit.core as dfm
from deepfmkit.fitters import StandardNLS

ifo = dfm.IfoConfig(ref_arml=0.1, meas_arml=0.2, phi=0.3)
laser = dfm.LaserConfig(fm=1e3, amp=1.2, psi=0.0)
laser.set_df_for_m(ifo, 6.0)
sim = dfm.SimConfig("ch0", laser, ifo, f_samp=200e3)
sim.use_exact_physics = False

frame = dfm.DeepFrame(sim_config=sim)
frame.simulate("ch0", n_seconds=0.04, mode="asd")
raw = frame.raws["ch0"]

fitter = StandardNLS({"n_cycles": 20, "n_harmonics": 10, "fit_params": ["amp", "m", "phi", "psi"]})
table = fitter.fit(raw, parallel=False, init_a=1.2, init_m=6.0, init_phi=0.3, init_psi=0.0)
print(table[["amp", "m", "phi", "psi", "dc", "fitok"]].mean())
```

Forty milliseconds is 40 cycles, so `n_cycles=20` produces two rows. The means sit on the configured amplitude, modulation depth, phases, and DC.

## StandardEKF

A five-state extended Kalman filter. The state, in order, is `amp`, `m`, `phi`, `psi`, `dc`. The process model is a random walk: each sample does `P = P + Q` and then a scalar measurement update. The measurement is

```
h = amp * cos(phi + m * cos(2 * pi * fm * t + psi)) + dc
```

That is the AC cosine plus a DC offset. On the ideal voltage with visibility 1, `amp` and `dc` both converge toward `laser.amp`.

Constructor config:

| Key | Default | Role |
|-----|---------|------|
| `P0_diag` | `[1.0] * 5` | Diagonal of the initial covariance |
| `Q_diag` | `[1e-6] * 5` | Diagonal of the process-noise covariance, added every sample |
| `R_val` | `None` | Measurement variance. `None` uses `var(voltage)` |

Both diagonals must have length 5. The class docstring quotes a different `Q_diag` default; the constructor uses `[1e-6] * 5`.

`fit(main_raw, init_a=1.6, init_m=6.0, init_phi=0.0, init_psi=0.0, verbose=True)` starts the state at `[init_a, init_m, init_phi, init_psi, mean(voltage)]`. `verbose=True` prints a line about Numba the first time the loop compiles. The compiled function is `_ekf_core_loop`. One row is stored at the end of each buffer. `ssq` is 0 and `fitok` is 1 on every row.

The first call pays for JIT compilation. Later calls on the same process reuse it.

## IntegratedEKF

A ten-state extended Kalman filter with a constant-velocity model. The state pairs are `(phi, phi_dot)`, `(psi, psi_dot)`, `(m, m_dot)`, `(amp, amp_dot)`, `(dc, dc_dot)`. Each pair advances by `[[1, dt], [0, 1]]` with `dt = 1 / f_samp`, then `Q` is added. The measurement is

```
h = amp * cos(phi + m * cos(2 * pi * fm * t + psi)) + dc
```

`amp` here is the AC amplitude. The rate columns are in the dataframe as `phi_dot`, `psi_dot`, `m_dot`, `amp_dot`, and `dc_dot`. `DeepFrame` copies those onto the `FitData`. `ssq` is 0 and `fitok` is 1.

The class docstring describes an 8-element state and an 8-element covariance. The loop is 10-dimensional, and the constructor defaults are length 10:

| Key | Default |
|-----|---------|
| `P0_diag` | `[1.0] * 10` |
| `Q_diag` | `[1e-6] * 10` |
| `R_val` | `None`, replaced by `var(voltage)` |

`fit` keywords:

| Keyword | Default | State it sets |
|---------|---------|----------------|
| `init_phi` | `0.0` | `phi`, with rate 0 |
| `init_psi` | `0.0` | `psi`, with rate 0 |
| `init_m` | `6.0` | `m`, with rate 0 |
| `init_c` | `std(voltage) * sqrt(2)` | AC amplitude `amp`, with rate 0 |
| `init_a` | `mean(voltage)` | DC offset `dc`, with rate 0 |
| `verbose` | `True` | Prints the Numba note |

`init_a` on this fitter is the DC guess. On `StandardNLS` and `StandardEKF`, `init_a` is the AC amplitude guess. `DeepFrame.fit(..., init_a=...)` forwards that same keyword to whichever fitter `method` selected.
