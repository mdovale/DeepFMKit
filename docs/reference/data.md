# Data

`deepfmkit.data` holds one voltage channel (`RawData`) or one fit (`FitData`), and reads and writes the text layout those objects use. `DeepFrame` is the loader that matches this layout. The `parse_header` methods on the two classes start one header line earlier, so they do not agree with files written by `to_txt`.

`open_txt_maybe_gzip(path, encoding="utf-8")` returns a text stream. A path whose suffix is `.gz` is opened with gzip. Any other suffix is opened as plain text.

## RawData

A dataclass. The voltage is a one-column pandas `DataFrame` in `data`. The simulator names that column `ch0`.

| Field | After a simulation |
|-------|--------------------|
| `label` | Channel name |
| `t0` | Start time. `"snr"` sets 0. `"asd"` leaves `None` |
| `f_samp` | Sample rate, hertz |
| `fm` | Modulation frequency, hertz |
| `sim` | The `SimConfig` that produced the record |
| `phi`, `phi_sim`, `phi_sim_noisy` | Phases from `"asd"`, radians. `None` after `"snr"` |
| `phi_sim_downsamp` | Filled by `DeepFrame.fit`, not by the generator |
| `f_noise`, `l_noise`, `s_noise`, `df_noise` | Noise series from `"asd"`. A source with zero ASD is the float `0.0` |
| `r_noise` | Declared on the class and left `None`. The simulator writes the RIN series to `a_noise` |

`info()` logs a summary of the label, file, `t0`, `f_samp`, `fm`, sample count, and duration. Duration is `len(data) / f_samp` seconds when `f_samp` is set.

`plot(title=None, label=None, ax=None, xrange=None, figsize=(12, 4), *args, **kwargs)` draws `data` against `arange(n) / f_samp` and returns the axes. `xrange` is `(xmin, xmax)` in seconds and triggers a y autoscale. Extra arguments go to `plot`. `f_samp` has to be set.

`to_txt(filename, compress=None, encoding="utf-8")` writes one channel and returns the path. `compress=True` writes gzip and appends `.gz` if it is missing. `compress=False` writes plain text. `compress=None` gzips only when the filename already ends in `.gz`.

The file is:

```
% fit_data
% Message goes here
% Number of channels: 1
% Start time: {t0}
% Sampling frequency: {f_samp}
% Modulation frequency: {fm}
% n: 0
% Downsampling factor: 0
% Fit data rate: 0
% Initial amplitude: 0
% Initial modulation depth: 0
%
ch0
{one sample per line}
```

The first line says `fit_data` even for a raw record. That is the string the method writes.

`parse_header()` requires `raw_file` (`ValueError` otherwise). It reads eleven lines and assigns `t0`, `f_samp`, and `fm` from the third, fourth, and fifth lines. `DeepFrame.load_raw` treats the third line as the channel count and shifts the rest by one, which matches `to_txt`.

## FitData

A dataclass of fit time series. Arrays are one value per buffer.

| Field | Unit or meaning |
|-------|-----------------|
| `ssq` | Sum of squares for NLS. Zeros for the Kalman filters |
| `amp` | AC amplitude, voltage units of the model |
| `m` | Modulation depth, radians |
| `phi` | Interferometric phase, radians, wrapped to `[-pi, pi]` by the NLS kernel |
| `psi` | Modulation phase, radians |
| `dc` | DC offset, voltage units |
| `tau` | One-way delay `m / (2 * pi * df)` in seconds, added by `DeepFrame.fit` |
| `time` | Seconds. See [deepframe.md](deepframe.md) for the one-sample shift |
| `n_cycles` | Modulation cycles per buffer |
| `R` | Samples per buffer |
| `fs` | Fit rate, hertz, `f_samp / R` |
| `f_samp`, `fm` | Copied from the raw record |
| `n_buf` | Number of buffers |
| `n_harmonics` | Default `DEFAULT_NDATA` (10) |
| `init_a`, `init_m`, `init_phi`, `init_psi` | Defaults 1.6, 6.0, 0.0, 0.0 |

Integrated-EKF rates are not fields. `DeepFrame.fit` sets `phi_dot`, `psi_dot`, `m_dot`, `amp_dot`, and `dc_dot` on the object when the dataframe has those columns.

`info()` logs the metadata. It formats `f_samp`, `fm`, `n_cycles`, `R`, `fs`, and `n_buf` with numeric formats, so those have to be set or the log statement raises.

`plot(xrange=None, timeaxis=True)` builds the six-panel figure from `dfm_axes` and returns `(ax_psi, ax_phi, ax_m, ax_amp, ax_dc, ax_ssq)`. `timeaxis=True` plots against `time` and labels the x axis in seconds. `timeaxis=False` plots against the buffer index. `ssq` is on a log axis. `xrange` sets the x limits and rescales each y axis.

`to_txt(filename, compress=None, encoding="utf-8")` uses the same compress rules as `RawData.to_txt` and returns the path. The body is one row of `ssq amp m phi psi dc` per buffer. The header is:

```
% fit_data
% Message goes here
% Number of channels: 1
% Start time: {t0}
% Sampling frequency: {f_samp}
% Modulation frequency: {fm}
% Modulation cycles per fit buffer: {n_cycles}
% Downsampling factor: {R}
% Fit data rate: {fs}
%
ssq0 amp0 m0 phi0 psi0 dc0
```

`n_cycles` and `R` are formatted as integers, so they must be set. `parse_header()` requires `fit_file`. It assigns `t0`, `f_samp`, `fm`, `n_cycles`, `R`, and `fs` starting at the channel-count line. `DeepFrame.load_fit` starts at that same line with the channel count, which matches this header.

```python
import deepfmkit.core as dfm

ifo = dfm.IfoConfig(ref_arml=0.1, meas_arml=0.2)
laser = dfm.LaserConfig(fm=1e3)
laser.set_df_for_m(ifo, 6.0)
sim = dfm.SimConfig("ch0", laser, ifo, f_samp=200e3)
sim.use_exact_physics = False
frame = dfm.DeepFrame(sim_config=sim)
frame.simulate("ch0", n_seconds=0.02, mode="asd")
raw = frame.raws["ch0"]
path = raw.to_txt("ch0_raw.txt")
print(path, len(raw.data), raw.f_samp, raw.fm)
```

The file is `ch0_raw.txt`, with 4000 samples, `f_samp` 200000, and `fm` 1000.
