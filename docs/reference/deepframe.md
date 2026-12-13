# DeepFrame

`deepfmkit.core.DeepFrame` holds one analysis session: simulation configs, voltage records, and fit results. `import deepfmkit.core as dfm` also exposes `IfoConfig`, `LaserConfig`, `SimConfig`, and `SignalGenerator`, because the module imports them.

```python
import deepfmkit.core as dfm

frame = dfm.DeepFrame()
```

## What it stores

| Attribute | Contents |
|-----------|----------|
| `sims` | `SimConfig` objects, keyed by `sim.label` |
| `raws` | `RawData` voltage records, keyed by the channel label |
| `fits` | `FitData` results, keyed by the fit label |
| `fits_df` | The pandas frame from the fitter, same keys as `fits` |
| `lasers`, `ifos` | Empty dicts. The class does not fill them. Laser and interferometer objects live on the `SimConfig`. |

A new frame also sets `n_harmonics = 10`, `init_a = 1.6`, and `init_m = 6.0`. `fit` does not read those three attributes. Initial guesses and the harmonic count are arguments of `fit`, and they fall back to `deepfmkit.fit.DEFAULT_GUESS` (`amp` 1.6, `m` 6, `phi` 0, `psi` 0) and `DEFAULT_NDATA` (10).

The constructor accepts one `SimConfig` (`sim_config`), a raw-file path (`raw_file`, with optional `raw_labels`), and a fit-file path (`fit_file`, with optional `fit_labels`). Each one that you pass is loaded immediately.

## Adding a channel

`add_sim(sim)` stores `sim` under `sim.label`. It raises `TypeError` if `sim` is not a `SimConfig`.

`new_sim(label=None)` builds a default `LaserConfig` and `IfoConfig`, wraps them in a `SimConfig`, stores it, and returns the label. With `label=None` the label is the current local time, `YYYYMMDD_HHMMSS`.

`create_witness_channel(main_channel_label, witness_channel_label, m_witness=None, delta_l_witness=None, *args, **kwargs)` adds a second `SimConfig` that shares the main channel's laser object. The witness interferometer copies `ref_arml` and `f_samp`, copies `fit_n`, and sets `arml_mod_amp` to 0. Extra positional and keyword arguments are forwarded to `IfoConfig`.

The optical-path difference is chosen from one target:

- both `m_witness` and `delta_l_witness` set: `ValueError`
- neither set: modulation index 0.1 rad
- `m_witness`: that index, in radians
- `delta_l_witness`: that one-way path difference, in meters, converted with `m = 2 * pi * df * delta_l / c`

`delta_l = m * c / (2 * pi * df)`, and `meas_arml = ref_arml + delta_l`. `KeyError` if the main label is missing. `ValueError` if `laser.df` is 0.

```python
import deepfmkit.core as dfm

ifo = dfm.IfoConfig(ref_arml=0.1, meas_arml=0.2)
laser = dfm.LaserConfig(fm=1e3)
laser.set_df_for_m(ifo, 6.0)
main = dfm.SimConfig("main", laser, ifo, f_samp=200e3)
frame = dfm.DeepFrame(sim_config=main)
frame.create_witness_channel("main", "witness", m_witness=0.5)
print(frame.sims["witness"].m)
print(frame.sims["witness"].laser is laser)
```

The printed modulation index is 0.5, and the witness uses the same laser object as the main channel.

## simulate

```python
frame.simulate(
    label,
    n_seconds,
    mode="asd",
    witness_label=None,
    snr_db=None,
    trial_num=0,
    timeshift_order=31,
    verbose=False,
)
```

`label` selects `self.sims[label]` (`KeyError` if it is missing). The call runs `SignalGenerator.generate` and stores each returned record in `self.raws` under that record's own `.label`, which is the `SimConfig` label. The generator's dict is keyed `"main"` and `"witness"`; `DeepFrame` does not keep those keys.

`mode` is `"asd"` or `"snr"`. `"snr"` needs `snr_db`. `witness_label` must already be in `self.sims`. `trial_num` seeds the noise. `timeshift_order` is the Lagrange order passed to the physics engine and must be an odd integer. See [physics.md](physics.md) for the voltage each mode produces and the errors it raises.

After a successful run, `sims[label].simtime` is the wall-clock duration of the call in seconds, and `sims[label].N` is the number of samples the generator wrote onto the config. The method returns `None`. If the generator returns an empty dict, the method logs a warning and leaves `raws` unchanged.

`f_samp / fm` should be an integer. The `"asd"` path warns when it is not.

## fit

```python
fit = frame.fit(
    label,
    method="nls",
    fit_label=None,
    fit_config=None,
    n_cycles=None,
    parallel=False,
)
```

`label` selects `self.raws[label]` (`KeyError` if it is missing). `method` is `"nls"`, `"ekf"`, or `"iekf"`. Anything else raises `ValueError` and the message lists those three names. `fit_label` defaults to `"{label}_{method}"`.

`n_cycles` is the number of modulation cycles in one fit buffer. If you omit it, the frame looks up `self.sims` by the raw record's `sim.label` and uses that config's `fit_n` (default 20). If the record has no `sim`, or that label is not in `self.sims`, the buffer is 20 cycles. Pass a positive `int`.

The buffer length stored on the `FitData` is

```
R = int(f_samp / fm * n_cycles)
fs = f_samp / R
n_buf = len(data) // R
```

`R` is samples per buffer, `fs` is the fit rate in hertz, and `n_buf` is the number of full buffers. If `n_buf` is 0 the method raises `ValueError`. The message refers to ``n_cyles``. The fitter then recomputes its own buffer length with `round` instead of truncation. When `f_samp / fm` is an integer, the two lengths match. A record whose length is not a multiple of that buffer length makes the NLS fitter raise `ValueError` from `reshape`.

`fit_config` is merged into the fitter constructor. These keywords are also copied into that config when they appear as direct arguments and are not already in `fit_config`: `P0_diag`, `Q_diag`, `R_val`, `n_harmonics`, `fit_params`, `init_psi_method`. Everything else is forwarded to the fitter's `fit` method. For NLS that includes `parallel` (default `True` on the fitter; pass `False` to stay in one process), `n_cores`, `skip_dc`, and the initial guesses `init_a`, `init_m`, `init_phi`, `init_psi`. For the Kalman filters it includes those guesses and `verbose` (default `True`, which prints a one-line note about Numba compilation).

If the raw record has a non-empty `phi_sim`, the method downsamples it with `vectorized_downsample(phi_sim, R)` and stores the result on `phi_sim_downsamp` before fitting.

The returned object is also stored in `self.fits[fit_label]`. The fitter's dataframe is stored in `self.fits_df[fit_label]`. Columns copied onto the `FitData` are `ssq`, `amp`, `m`, `phi`, `psi`, and `dc`. For `"nls"`, `"ekf"`, and `"iekf"` the frame adds

```
tau = m / (2 * pi * laser.df)
```

in seconds, which is the one-way delay `abs(meas_arml - ref_arml) / c` when `m` was produced by `set_df_for_m`. If the record has no `sim`, or `laser.df` is 0, `tau` is 0. Integrated-EKF rate columns (`phi_dot`, `psi_dot`, `m_dot`, `amp_dot`, `dc_dot`) are copied onto the `FitData` as extra attributes when the dataframe has them. `fitok` stays on the dataframe only.

`time` is `arange(n_buf) / fs`. When there are at least two buffers, one fit-sample interval is added, so the stamp sits at the end of each buffer. A single buffer stays at 0.

An empty dataframe logs a warning and the method returns `None`.

The three fitters are documented in [fitters.md](fitters.md). A short NLS call is the [home page](../index.md) example. An EKF call on a moving arm:

```python
import deepfmkit.core as dfm

ifo = dfm.IfoConfig(ref_arml=0.1, meas_arml=0.2, arml_mod_f=5.0, arml_mod_amp=10e-9)
laser = dfm.LaserConfig(fm=1e3, amp=1.5)
laser.set_df_for_m(ifo, 6.0)
sim = dfm.SimConfig("moving", laser, ifo, f_samp=200e3)
sim.use_exact_physics = False

frame = dfm.DeepFrame(sim_config=sim)
frame.simulate("moving", n_seconds=0.05, mode="snr", snr_db=80, trial_num=1)
fit = frame.fit(
    "moving",
    method="ekf",
    n_cycles=10,
    verbose=False,
    fit_config={"P0_diag": [1.0] * 5, "Q_diag": [1e-6] * 5},
)
print(fit.phi.shape, fit.m.shape)
```

`n_seconds=0.05` at `fm=1e3` is 50 modulation cycles, so `n_cycles=10` yields five fit points. The first call compiles the Numba loop.

## Reading and writing text files

`load_raw(raw_file=None, labels=None)` reads a raw file. `load_fit(fit_file=None, labels=None)` reads a fit file. Omit the path to reuse `self.raw_file` or `self.fit_file`. With no path stored, both raise `ValueError`.

The header is eleven lines. The loader keeps digits and `.` from lines 3 through 11 (1-based) and interprets them in this order:

| Raw file | Fit file |
|----------|----------|
| channel count | channel count |
| start time `t0` | start time `t0` |
| sampling frequency, Hz | sampling frequency, Hz |
| modulation frequency, Hz | modulation frequency, Hz |
| | cycles per buffer `n_cycles` |
| | downsampling factor `R` |
| | fit rate `fs`, Hz |

`labels` must have one entry per channel or the method raises `AssertionError`. With `labels=None`, channel `c` is named `"{path}_ch{c}"`.

Raw samples start on line 14, separated by spaces, one column per channel. Each channel becomes a `RawData` whose dataframe column is `ch0`, `ch1`, and so on, regardless of which file column it came from. Pandas reads `.gz` paths.

Fit samples start after the 11-line header. Channel `k` occupies six columns: `ssq`, `amp`, `m`, `phi`, `psi`, `dc`. `time` is built as `arange(n_buf) / fs`, plus one fit sample when there are at least two buffers. `n_harmonics` on a loaded fit is the frame's current `n_harmonics` (10), not a value from the file.

`to_txt(filepath="./", labels=None)` writes every fit in `self.fits`, or just the listed labels, by calling `FitData.to_txt`. The filename is `filepath + label + ".txt"`, so `filepath` needs a trailing separator if it is a directory. The layout is the one `FitData.to_txt` writes. The method returns `None`.

`RawData.parse_header` and `FitData.parse_header` start one line earlier than this loader, so they do not match files written by `to_txt`. Use `DeepFrame.load_raw` and `DeepFrame.load_fit` for those files. The on-disk layout is in [data.md](data.md).

## Plots

`plot`, `plot_comparison`, and `plot_diff` forward to `plot_fit`, `plot_fit_comparison`, and `plot_fit_difference`. `plot` does not accept `relabels`; call `deepfmkit.plotting.plot_fit` if you need that argument. Axes, accepted parameter names, and the errors are in [plotting.md](plotting.md).

```python
axes = frame.plot(which=["phi", "m"])
ax = frame.plot(labels=["ch0_nls"], which="phi")
frame.plot_comparison("fit_a", "fit_b", which=["phi"])
frame.plot_diff("fit_a", "fit_b", which=["phi"])
```

A single parameter returns one `Axes`. Several parameters return a list of axes, top to bottom in the order you asked for.
