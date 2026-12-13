# Noise

`deepfmkit.noise` generates white, red, pink, and `1/f^alpha` series. The physics engine uses `alpha_noise` for colored ASDs and its own Gaussian draw for white ASDs. The RMS convention in this module is not the white-noise convention in [physics.md](physics.md).

Importing the module JIT-compiles the filter cascade on first use of `alpha_noise` or `pink_noise`.

## white_noise

```python
from deepfmkit.noise import white_noise

gen = white_noise(f_sample, psd=1.0, seed=None)
samples = gen.get_series(npts)
```

`f_sample` is the sample rate in hertz. `psd` is the two-sided density. Samples are `Normal(0, rms)` with

```
rms = sqrt(psd * f_sample)
```

`tests/test_noise.py` locks that RMS to 1 percent relative on `2**18` samples. The class docstring also mentions `sqrt(psd * f_sample / 2)`. The constructor and the test use `sqrt(psd * f_sample)`.

`seed` is passed to `numpy.random.default_rng`. `None` draws from system entropy. The same seed reproduces `get_series`.

`get_series(npts)` returns a 1-D array of length `npts`. `npts` above `np.iinfo(np.intp).max` raises `ValueError`. `get_sample()` returns one float from an internal buffer of 4096 samples, refilled by `get_series`. `fs` and `rms` are read-only attributes.

```python
from deepfmkit.noise import white_noise
import numpy as np

gen = white_noise(f_sample=1000.0, psd=1.0, seed=123)
series = gen.get_series(4)
print(series.shape, gen.rms, np.sqrt(1.0 * 1000.0))
```

`rms` is `sqrt(1000)`.

## red_noise

`red_noise(f_sample, f_min, init_filter=True, seed=None)` is a `1/f^2` spectrum, flat below `f_min`, driven by `white_noise(..., psd=1)`. The filter is one `lfilter` section:

```
a = [2 * pi * f_min]
b = [1, -exp(-2 * pi * f_min / f_sample)]
scale = 1 / (f_sample * f_min)
```

The class docstring says the two-sided PSD is 1 at 1 Hz. The test locks the Welch log-log slope to within 0.1 of -2 between `2 * f_min` and `f_sample / 4`. It does not lock the intercept.

`init_filter=True` discards `ceil(2 * f_sample / f_min)` samples before the first value you request, in chunks of at most 150000000. `get_series` and `get_sample` match `white_noise`. `fs` and `fmin` are the sample rate and the cutoff you passed. The same `npts` limit raises `ValueError`.

## alpha_noise

```python
from deepfmkit.noise import alpha_noise

gen = alpha_noise(f_sample, f_min, f_max, alpha, init_filter=True, seed=None)
```

`alpha` must lie in `[0.01, 2.0]` (`ValueError` otherwise). `f_sample` must be at least `2 * f_max` (`ValueError` otherwise). The spectrum is whitened below `f_min` and above `f_max`.

The cascade has `ceil(4.5 * log10(omega_max / omega_min))` first-order sections, with poles spaced in log frequency. The cascade output is multiplied by `1 / f_max ** (alpha / 2)`. The class docstring says this puts the two-sided PSD at 1 at 1 Hz. The tests lock the Welch log-log slope to within 0.15 of `-alpha` between `2 * f_min` and `f_max / 2`, for `alpha` in `{0.5, 1, 1.5, 2}`. They do not lock the intercept.

`fmin` and `fmax` on the object are the first pole and the last zero of that cascade, in hertz, not the `f_min` and `f_max` you passed. `alpha` and `fs` are the values you passed. `init_filter` and `get_series` behave as they do for `red_noise`, using this effective `fmin` for the settling length.

The physics engine builds one of these generators per exponent, with `f_min = f_samp / n_samples` and `f_max = f_samp / 2`, then multiplies the series by `target_asd / sqrt(2)`.

## pink_noise

`pink_noise(f_sample, f_min, f_max, init_filter=True, seed=None)` is `alpha_noise` with `alpha=1`. It has the same cutoff check, the same scale, and the same attributes except that `alpha` is fixed.
