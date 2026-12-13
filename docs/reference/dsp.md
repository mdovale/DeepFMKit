# DSP

`deepfmkit.dsp` is the fractional delay used by the physics engine, a block averager, and three DC estimates. `timeshift` and `lagrange_taps` come from the PyTDI project.

## timeshift

```python
from deepfmkit.dsp import timeshift

shifted = timeshift(data, shifts, order=31)
```

`data` is a 1-D array. `shifts` is in samples. `shifts` may be one number or an array the same length as `data`. A positive shift replaces sample `i` with the input at index `i + shift`, and the end of the record is held at the last sample. A negative shift holds the first sample at the start. The function docstring describes the opposite sign. `tests/test_dsp.py` locks the sign used here. The physics engine passes `-(tau * f_samp)` for a positive time-of-flight `tau`, which moves the waveform later.

`order` is the Lagrange order and must be an odd integer. An even order raises `ValueError`. A time-varying `shifts` whose length is not `data.size` raises `ValueError`.

A length-0 or length-1 `data` is returned unchanged (a length-1 array comes back as a Python float). All-zero shifts return `data`. A constant shift past either end of the record returns that end sample repeated.

The filter has `order + 1` taps. `order=31` is the physics default.

```python
import numpy as np
from deepfmkit.dsp import timeshift

t = np.arange(8, dtype=float)
delayed = timeshift(t, 1.0, order=1)
print(delayed)
```

`order=1` is linear interpolation. A shift of `+1` on `0, 1, ..., 7` returns `1, 2, 3, 4, 5, 6, 7, 7`.

## lagrange_taps

```python
taps = lagrange_taps(shift_fracs, halfp)
```

`shift_fracs` is an array of fractional delays, each typically in `[0, 1)`. `halfp` is the number of taps on each side of the center. The return has shape `(len(shift_fracs), 2 * halfp)`. `halfp=1` is linear interpolation: the two taps are `1 - frac` and `frac`. `timeshift` calls this with `halfp = (order + 1) // 2`.

## vectorized_downsample

```python
from deepfmkit.dsp import vectorized_downsample

averaged = vectorized_downsample(signal, R)
```

`R` is the integer block length. The function trims `signal` to a multiple of `R`, reshapes to `(-1, R)`, and returns the mean of each row. The sampling rate drops by `R`.

If `R` is not a positive `int`, the function prints a message and returns an empty array. If `signal` is shorter than `R`, the return is empty. A leftover tail shorter than `R` is dropped. `DeepFrame.fit` uses this to downsample `phi_sim` onto the fit grid.

```python
import numpy as np
from deepfmkit.dsp import vectorized_downsample

print(vectorized_downsample(np.arange(6, dtype=float), 2))
```

The means of `(0, 1)`, `(2, 3)`, and `(4, 5)` are `0.5, 2.5, 4.5`.

## mean_filter

```python
from deepfmkit.dsp import mean_filter

dc = mean_filter(data, method="mean", C=0.0, m=0.0, phi=0.0)
```

`method` is one of:

| Method | Result |
|--------|--------|
| `"mean"` | `mean(data)` |
| `"midpoint"` | `(max(data) + min(data)) / 2` |
| `"bessel"` | `mean(data) - C * cos(phi) * j0(m)` |

`"bessel"` is what `StandardNLS` uses for `dc`, with `C`, `m`, and `phi` equal to the fitted amplitude, modulation depth, and interferometric phase. It raises `ValueError` if `C == 0` or `m == 0`. Any other `method` raises `ValueError` naming `"mean"`, `"midpoint"`, and `"bessel"`.

On `A * (1 + cos(phi + m * cos(...)))` the Bessel correction returns `A`, which is why a visibility of 1 recovers `laser.amp` as `dc`.
