# NLS kernel

`deepfmkit.fit` is the Levenberg–Marquardt fit for one buffer of demodulated harmonics. `StandardNLS` calls `fit` after it has formed the I/Q vector. You can call `fit` on a vector you built yourself.

## The harmonic model

For harmonic `j = 1 ... n_harmonics`, with parameters `amp`, `m`, `phi`, and `psi`:

```
common = amp * cos(phi + j * pi / 2) * jv(j, m)
Q_j =  common * cos(j * psi)
I_j = -common * sin(j * psi)
```

`jv` is `scipy.special.jv`. The data argument is a 1-D array of length `2 * n_harmonics`: `Q_1 ... Q_N` followed by `I_1 ... I_N`. The sum of squares is the squared Euclidean norm of `data - model`.

`StandardNLS` builds that vector from a voltage buffer. For harmonic index `n` starting at 0, with `w0 = 2 * pi * fm / f_samp` radians per sample:

```
Q = mean(voltage * cos((n + 1) * w0 * t))
I = mean(voltage * sin((n + 1) * w0 * t))
```

`t` is `0, 1, ..., R-1` in samples. `calculate_quadratures(n, data, w0)` returns the two instantaneous products, before the mean. `n` is that zero-based index, so `n=0` is the first harmonic.

Parameters you do not list in `fit_params` stay at `DEFAULT_GUESS`: `amp` 1.6, `m` 6.0, `phi` 0.0, `psi` 0.0. `ALL_PARAMS` is `["amp", "m", "phi", "psi"]`. `DEFAULT_NDATA` is 10. `NPARMS` is 4.

## fit

```python
from deepfmkit.fit import fit, ALL_PARAMS

status, params, ssq = fit(n_harmonics, data, parm, fit_params=ALL_PARAMS)
```

`parm` is the initial guess for the active parameters only, in the order of `fit_params`. The return is:

| Value | Meaning |
|-------|---------|
| `status` | `0` if the first attempt ends below `FITOK_THRESHOLD` (`1e-3`). `1` if a retry does. `2` if the sum of squares stays at or above `1e-3` |
| `params` | Length-4 array `[amp, m, phi, psi]`. `phi` is wrapped into `[-pi, pi]` |
| `ssq` | Final sum of squares |

The retry runs only when `fit_params` is all four names. It grid-searches `m` from 3 to 30 in steps of 0.5, with `psi` held at 0, and estimates `amp` and `phi` from the harmonics whose Bessel weight exceeds 0.05. A constrained fit that misses the threshold returns status 2 and does not search.

Each attempt takes at most `MAX_LMA_STEPS` (100) iterations. A trial step is kept only when it lowers the sum of squares. The damping values tried, in order, are 0, `1e-7`, `1e-5`, `1e-3`, `0.1`, 1, 10, and 100, and the first one that improves the sum of squares is accepted. The iteration also stops when the parameter vector moves by less than `LMA_CONVERGENCE_PARAM_CHANGE` (`1e-9`). `msolve` returns a zero step when the damped normal matrix is singular, and the caller does not see `LinAlgError`.

```python
import numpy as np
from scipy.special import jv
from deepfmkit.fit import fit

amp, m, phi, psi = 1.5, 6.321, np.pi / 4, -np.pi / 8
n_harmonics = 20
j = np.arange(1, n_harmonics + 1)
common = amp * np.cos(phi + j * np.pi / 2) * jv(j, m)
data = np.concatenate([common * np.cos(j * psi), -common * np.sin(j * psi)])
guess = np.array([amp * 0.9, m * 1.1, phi * 1.2, psi * 0.8])

status, params, ssq = fit(n_harmonics, data, guess)
print(status, params, ssq)
```

Started from that nearby guess, the status is 0, the sum of squares is numerically 0, and `params` matches `amp`, `m`, `phi`, and `psi`. `tests/test_fit.py` locks this case. The default guess `(1.6, 6, 0, 0)` is not a reliable start for every `(m, phi, psi)`. A start that stays above `1e-3` after the retry returns status 2.

## ssqf, ssq_jac_grad, msolve

`ssqf(n_harmonics, data, param, fit_params=ALL_PARAMS)` returns the sum of squares. `param` is the active vector, same layout as `fit`.

`ssq_jac_grad(...)` returns `(ssq, JTJ.flatten(), gradient)`. `JTJ` is `J.T @ J` with one column per active parameter, in `fit_params` order. `gradient` is `J.T @ residual`, and the residual is `data - model`. The derivative of `J_j(m)` uses `0.5 * (J_{j-1}(m) - J_{j+1}(m))`.

`msolve(lam, a_g_mat, b_g_mat)` solves `(JTJ + lam * diag(JTJ)) dp = gradient`. `a_g_mat` is the flattened `JTJ` from `ssq_jac_grad`. The result is `dp`. A singular matrix returns zeros of the same length as `b_g_mat`.

`calculate_quadratures` is the demodulator above. It does not average.
