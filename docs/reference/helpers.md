# Helpers

`deepfmkit.helpers` is the Jacobian of the harmonic model and a Cramer–Rao estimate of the uncertainty on `m`. Neither function is called by `DeepFrame` or by the fitters. The fitter uses the Jacobian inside `deepfmkit.fit.ssq_jac_grad`, which is the same model with a selectable parameter list.

## calculate_jacobian

```python
from deepfmkit.helpers import calculate_jacobian
import numpy as np

J = calculate_jacobian(n_harmonics, np.array([amp, m, phi, psi]))
```

`param` is length 4: `amp`, `m`, `phi`, `psi`. `J` has shape `(2 * n_harmonics, 4)`. Rows `0 .. N-1` are the derivatives of `Q_1 .. Q_N`. Rows `N .. 2N-1` are the derivatives of `I_1 .. I_N`. Columns are `amp`, `m`, `phi`, `psi`.

The model matches [nls.md](nls.md):

```
common = amp * cos(phi + j * pi / 2) * jv(j, m)
Q_j =  common * cos(j * psi)
I_j = -common * sin(j * psi)
```

The `m` column uses `0.5 * (jv(j - 1, m) - jv(j + 1, m))`. If `amp` is 0, the amplitude column is left at 0.

## calculate_m_precision

```python
from deepfmkit.helpers import calculate_m_precision

delta_m = calculate_m_precision(m_range, n_harmonics, snr_db)
```

`m_range` is an array of modulation depths in radians. The return has the same shape and is the Cramer–Rao standard deviation of `m`, in radians. A singular Fisher matrix becomes `inf` for that entry. `LinAlgError` is the only failure handled that way.

The calculation fixes `amp = 1`, `phi = pi/4`, and `psi = 0`, and varies `m`. `snr_db` is an amplitude signal-to-noise ratio against that unit amplitude:

```
snr_linear = 10 ** (snr_db / 20)
noise_variance = (1 / snr_linear) ** 2
```

The covariance is `noise_variance * inv(J.T @ J)`, and `delta_m` is the square root of the `m` diagonal entry. This is the bound for the harmonic model with additive noise on the I/Q vector. It is not the variance `DeepFrame.fit` reports. The fitter does not return a covariance.

```python
import numpy as np
from deepfmkit.helpers import calculate_jacobian, calculate_m_precision

J = calculate_jacobian(4, np.array([1.0, 6.0, 0.2, -0.1]))
delta = calculate_m_precision(np.array([6.0]), n_harmonics=10, snr_db=60.0)
print(J.shape, delta.shape, np.isfinite(delta[0]))
```

`J` is `(8, 4)`. `delta` is a length-1 array and is finite at `m = 6`.
