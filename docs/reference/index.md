# DeepFMKit reference

These notes follow the modules under `deepfmkit/`. A name that starts with `_` is a helper and is not listed. `import deepfmkit` sets `__version__` from the installed distribution (`"0+unknown"` in a checkout that has not been installed) and exports nothing else.

## What you call

Most sessions go through `DeepFrame`: configure a channel, simulate or load a voltage, fit it, and plot the parameters. The physics objects, the fitters, and the file containers are the pieces that class drives. You can also call them yourself.

| Area | Note | Module |
|------|------|--------|
| Session object | [deepframe.md](deepframe.md) | `deepfmkit/core.py` |
| Laser, interferometer, voltage | [physics.md](physics.md) | `deepfmkit/physics.py` |
| NLS, EKF, integrated EKF | [fitters.md](fitters.md) | `deepfmkit/fitters.py` |
| One-buffer Levenberg–Marquardt fit | [nls.md](nls.md) | `deepfmkit/fit.py` |
| Sweeps and Monte Carlo | [experiments.md](experiments.md) | `deepfmkit/experiments.py`, `deepfmkit/factories.py` |
| Voltage and fit containers, text files | [data.md](data.md) | `deepfmkit/data.py` |
| Modulation shapes | [waveforms.md](waveforms.md) | `deepfmkit/waveforms.py` |
| White, red, pink, and 1/f^alpha series | [noise.md](noise.md) | `deepfmkit/noise.py` |
| Fractional delay, averaging, DC | [dsp.md](dsp.md) | `deepfmkit/dsp.py` |
| Figures | [plotting.md](plotting.md) | `deepfmkit/plotting.py` |
| Jacobian and a Cramer–Rao estimate for `m` | [helpers.md](helpers.md) | `deepfmkit/helpers.py` |

## Conventions that show up in more than one module

The modulation index on a channel is `m = 2 * pi * df * abs(meas_arml - ref_arml) / c`, with `df` in hertz, the arm lengths in meters, and `m` in radians. `LaserConfig.set_df_for_m` inverts that for a requested `m`.

The ideal voltage used by the simplified simulator and by both Kalman filters is

```
v(t) = A * (1 + V * cos(phi + m * cos(2 * pi * fm * t + psi)))
```

`A` is `laser.amp`, `V` is `ifo.visibility`, `phi` is `ifo.phi` in radians, and `psi` is `laser.psi` in radians. The NLS fitter does not fit that time-domain expression directly. It fits the harmonic model in [nls.md](nls.md). On this ideal signal with `V = 1`, that fit returns `amp` and `dc` equal to `A`.

`f_samp / fm` should be an integer. The simulator warns when it is not, because the harmonic demodulation is then no longer orthogonal on a whole number of samples per cycle. `DeepFrame` and the fitters also compute the buffer length from that ratio, and they round it differently. When the ratio is an integer, both sides agree.

Noise colors stored on `LaserConfig` and `IfoConfig` are either white (`alpha == 0`) or a power law with the exponent in \([0.01, 2]\).

## Related docs

`README.md` is the short overview and contains longer workflow sketches. Where it disagrees with these notes, the code and the tests win. The notebooks under `notebooks/` are tutorials and are not part of this site.
