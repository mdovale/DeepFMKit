# Physics

`deepfmkit.physics` describes one interferometer channel and generates its voltage. `IfoConfig` and `LaserConfig` are dataclasses, so their checks run at construction. `SimConfig` is an ordinary class. Its `__post_init__` is never called by the constructor.

`is_valid_alpha(alpha)` is true when `alpha` is finite and either `0.0` or inside `[0.01, 2.0]`. `validate_alpha(alpha, name)` raises `ValueError` otherwise. The message names the field and states that interval.

## IfoConfig

The interferometer. Lengths are meters, phases are radians, frequencies are hertz.

| Field | Default | Meaning |
|-------|---------|---------|
| `label` | `"IFO"` | Name |
| `visibility` | `1.0` | Fringe contrast, from 0 to 1 inclusive |
| `phi` | `0.0` | Static interferometric phase, radians |
| `ref_arml` | `0.1` | Reference arm, meters, must be finite and `> 0` |
| `meas_arml` | `0.3` | Measurement arm, meters, must be finite and `> 0` |
| `arml_mod_f` | `5.0` | Frequency of a prescribed sinusoidal arm motion, hertz, `>= 0` |
| `arml_mod_amp` | `0.0` | Amplitude of that motion, meters, `>= 0` |
| `arml_mod_psi` | `0.0` | Phase of that motion, radians |
| `arml_n` | `0.0` | Arm-length noise ASD at 1 Hz, m/sqrt(Hz), `>= 0` |
| `arml_n_alpha` | `2.0` | Exponent of that noise |
| `s_n` | `0.0` | Additive voltage noise ASD at 1 Hz |
| `s_n_alpha` | `0.0` | Exponent of that noise |

`s_n` is added to the photodetector voltage after the interference, so it is in voltage units per square-root hertz when `laser.amp` is in volts. The class docstring calls the unit V/sqrt(Hz). The `ValueError` raised for a negative `s_n` says m/sqrt(Hz).

The arm motion added to the measurement path is `arml_mod_amp * sin(2 * pi * arml_mod_f * t + arml_mod_psi)`.

## LaserConfig

The laser. One instance can be shared by several `SimConfig` objects.

| Field | Default | Meaning |
|-------|---------|---------|
| `label` | `"Laser"` | Name |
| `wavelength` | `1.064e-6` | Vacuum wavelength, meters, must be `> 0` |
| `amp` | `1.0` | Scale `A` of the voltage model |
| `fm` | `1000.0` | Modulation frequency, hertz, must be `> 0` |
| `df` | `3e9` | Peak frequency deviation, hertz, must be `> 0` at construction |
| `psi` | `0.0` | Modulation phase, radians |
| `waveform_func` | `waveforms.cosine` | Called as `waveform_func(omega * t + psi, **waveform_kwargs)` |
| `waveform_kwargs` | `{}` | Extra arguments for that function |
| `f_n` | `0.0` | Frequency-noise ASD at 1 Hz, Hz/sqrt(Hz) |
| `df_n` | `0.0` | Modulation-amplitude noise ASD at 1 Hz, Hz/sqrt(Hz) |
| `r_n` | `0.0` | Fractional amplitude-noise ASD at 1 Hz |
| `f_n_alpha` | `2.0` | Exponent of `f_n` |
| `df_n_alpha` | `0.0` | Exponent of `df_n` |
| `r_n_alpha` | `0.0` | Exponent of `r_n` |

`waveform_func` must be callable (`TypeError` otherwise). Noise ASDs must be finite and `>= 0`. A bad exponent raises `ValueError` and names every offending field.

`r_n` does not enter as a voltage. The simulator forms `amp * (1 + rin_series)`. The series is dimensionless, and `r_n` is its ASD at 1 Hz. The attribute text says V/sqrt(Hz).

`set_df_for_m(ifo, m)` and `set_df_for_effect(ifo, m)` write

```
df = m * c / (2 * pi * abs(meas_arml - ref_arml))
```

`m` is in radians. If the optical-path difference is 0, `df` is set to 0 and a warning is logged. That assignment happens after construction, so it is allowed even though the constructor rejects `df <= 0`. The exact-physics path then hits a zero deviation. If `fm` is not positive when that path runs, it raises `ValueError` with the text `Cannot run physics model when laser 'df' is zero.`

`plot_waveform(n_cycles=3, n_points_per_cycle=1000)` draws the unitless waveform and the integrated phase `2 * pi * df * cumsum(g) * dt`, in radians, against time in milliseconds. It returns the two axes.

`plot(n_cycles=3, n_points_per_cycle=1000, noise_seed=1)` builds a temporary interferometer with modulation index `1e-3`, runs the physics engine, and draws the normalized voltage and the phase. It returns the two axes. If `fm` is 0 it logs a warning and returns `(None, None)`.

```python
from deepfmkit.physics import IfoConfig, LaserConfig

ifo = IfoConfig(ref_arml=0.1, meas_arml=0.3)
laser = LaserConfig(fm=1e3)
laser.set_df_for_m(ifo, 6.0)
print(laser.df)
axes = laser.plot_waveform(n_cycles=2, n_points_per_cycle=200)
```

For a 0.2 m path difference the printed `df` is `6 * c / (2 * pi * 0.2)` hertz.

## SimConfig

```python
sim = SimConfig(label, laser_config, ifo_config, f_samp=200e3)
```

`label` is the channel name. The laser and interferometer are stored as `sim.laser` and `sim.ifo`. `f_samp` is the sample rate in hertz. `use_exact_physics` starts as `True`. `fit_n` starts as 20 cycles per fit buffer, and `f_fit` is `laser.fm / fit_n` hertz. `N` starts at 0 and `simtime` starts at `None`; the generator and `DeepFrame.simulate` fill them.

`sim.m` is the modulation index in radians, recomputed from `df` and the arm lengths on every read. It is 0 when the arms are equal. Assigning to `sim.m` fails because it is a property.

`info()` logs a multi-line summary. It does not print unless logging is configured.

`plot_harmonics(N=10, figsize=(3.5, 3.5), dpi=150, ax=None, ylim=None)` draws a polar plot of the first `N` harmonic amplitudes with `C = laser.amp * ifo.visibility`. `plot_harmonics_vs_phi(N=5, phi_range=linspace(0, 2*pi, 200))` draws the real and imaginary parts against `phi`. Both return the axes. The formulas are in [plotting.md](plotting.md).

## SignalGenerator

```python
from deepfmkit.physics import SignalGenerator

channels = SignalGenerator().generate(
    main_config,
    n_seconds,
    mode="asd",
    trial_num=0,
    witness_config=None,
    snr_db=None,
    external_noise=None,
    timeshift_order=31,
    verbose=False,
)
voltage = channels["main"].data["ch0"].to_numpy()
```

The returned dict is keyed `"main"` and, when `witness_config` is passed to `"asd"`, `"witness"`. Each value is a `RawData`. `mode="snr"` always returns only `"main"`.

`TypeError` if `main_config` is not a `SimConfig` whose `.laser` is a `LaserConfig` and whose `.ifo` is an `IfoConfig`. The same check applies to `witness_config` when it is not `None`. `ValueError` if `mode` is not `"asd"` or `"snr"`. `"snr"` with `snr_db=None` raises `ValueError`.

### mode="snr"

The generator builds the ideal voltage on `int(n_seconds * f_samp)` samples and adds white noise to the AC part. `use_exact_physics`, `witness_config`, and `external_noise` are not used.

```
v(t) = amp * (1 + visibility * cos(phi + m * cos(2 * pi * fm * t + psi)))
```

The noise is `RandomState(trial_num)`. Its variance is the AC power divided by `10 ** (snr_db / 10)`. The record's `phi`, `phi_sim`, and noise arrays stay `None`. `t0` is 0.

### mode="asd"

The length is a whole number of modulation cycles: `requested_cycles = round(n_seconds * fm)`, and each cycle has `round(f_samp / fm)` samples. Fewer than one cycle raises `ValueError`. A non-integer `f_samp / fm` logs a warning.

The run is padded on both sides by enough cycles to cover the longest arm delay plus half the Lagrange kernel, times 1.1, and the padding is cropped off before the record is returned. `timeshift_order` must be odd; an even order raises `ValueError` inside `timeshift`.

With `use_exact_physics` left `True`, the modulation phase is the integral of the frequency waveform, delayed on each arm by the round-trip time `arm_length / c` with a Lagrange interpolator of the requested order. `waveforms.cosine` and `waveforms.shd` use closed forms. Any other waveform is integrated on a grid 16 times finer and decimated. The interferometric modulation is the difference of the two delayed phases. Laser frequency noise is delayed the same way and integrated to a phase. Arm motion and arm-length noise are included in the measurement-arm delay, and they also add a carrier phase `(2 * pi / wavelength) * displacement`.

With `use_exact_physics = False`, the modulation phase is `m * cos(2 * pi * fm * t + psi)`, scaled by `1 + df_noise / df` when `df` is not 0. Frequency noise contributes `2 * pi * f_noise * (meas_arml - ref_arml) / c`.

In both models the voltage is

```
amp * (1 + rin) * (1 + visibility * cos(phase)) + electronic
```

`df` noise scales the modulation phase by `1 + df_noise / df`.

Colored noise (`alpha` in `[0.01, 2]`) comes from `alpha_noise`, whose two-sided basis is then multiplied by `asd / sqrt(2)`. White noise (`alpha == 0`) is Gaussian with standard deviation `asd * sqrt(f_samp / 2)`. Any other exponent raises `ValueError`. A negative ASD raises `ValueError`. `trial_num` changes the seeds. `f_min` for the colored generators is `f_samp / n_samples` and `f_max` is the Nyquist frequency.

`external_noise` replaces internal generation. The keys copied onto the noise dict are `laser_frequency`, `amplitude`, `df`, and `armlength`. The voltage step reads `laser_frequency`, `laser_rin`, `df`, `armlength`, and `electronic`. A series stored under `amplitude` is not read. Missing keys become 0.

The main `RawData` then holds:

| Attribute | Contents |
|-----------|----------|
| `data["ch0"]` | Voltage samples |
| `phi` | Full interferometric phase, radians, including modulation |
| `phi_sim` | `phi` of the carrier plus the arm motion, without laser frequency noise and without the modulation |
| `phi_sim_noisy` | `phi_sim` plus the laser-frequency phase |
| `f_noise` | Laser frequency noise series |
| `a_noise` | The RIN series. The dataclass field for this is `r_noise`, which stays `None` |
| `l_noise` | Arm-length noise series, meters |
| `s_noise` | Electronic noise series |
| `df_noise` | Modulation-amplitude noise series |

A zero ASD is stored as the float `0.0` rather than an array. `verbose=True` shows a tqdm bar.

A witness channel reuses the main laser-noise series, adds its own arm-length and electronic noise, and is marked dynamic. On the witness record, `l_noise` is filled from `witness_electronic`, not from the witness arm-length series.

```python
from deepfmkit.physics import IfoConfig, LaserConfig, SimConfig, SignalGenerator

ifo = IfoConfig(ref_arml=0.10, meas_arml=0.15, phi=0.4)
laser = LaserConfig(fm=1e3, amp=1.0, psi=0.2)
laser.set_df_for_m(ifo, 6.0)
sim = SimConfig("ch0", laser, ifo, f_samp=200e3)
sim.use_exact_physics = False

out = SignalGenerator().generate(sim, n_seconds=0.01, mode="asd", trial_num=0)
print(out["main"].data["ch0"].shape, sim.m)
```

Ten modulation cycles at 1 kHz and 200 kHz sampling give 2000 samples, and `sim.m` is 6.
