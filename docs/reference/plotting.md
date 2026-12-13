# Plotting

`deepfmkit.plotting` draws fit time series, raw voltages, spectra, and the ideal harmonic pattern. Importing the module, which `deepfmkit.core` does, calls `matplotlib.pyplot.rcParams.update(default_rc)` and replaces the active style. `default_rc` is the dict that update applies. `legend_params` is the dict `apply_legend` uses: location `"best"`, fontsize 8, frame on.

`DeepFrame.plot`, `plot_comparison`, and `plot_diff` are thin wrappers around `plot_fit`, `plot_fit_comparison`, and `plot_fit_difference`. They do not call `plt.show()`.

The fit panels accept `which` as a list, or as one string. The names that are drawn are `psi`, `phi`, `m`, `amp`, `dc`, and `ssq`, in the order you give them. Any other name is dropped. If none remain, the function prints `No valid parameters selected to plot.` and returns `[]`. One panel returns that `Axes`. Several panels return a list. `ssq` is a semilogy. The x axis is `FitData.time` in seconds.

Y labels: `psi` and `phi` in radians, `m` in radians, `amp` as `C` in volts, `dc` in volts, `ssq` as `SSQ`. A difference plot uses the same units and takes the absolute difference of `ssq`.

## plot_fit

```python
from deepfmkit.plotting import plot_fit

axes = plot_fit(
    framework,
    labels=None,
    relabels=None,
    which=None,
    figsize=None,
    dpi=150,
    xrange=None,
    styles=None,
)
```

`framework` is any object with a `.fits` dict of `FitData`. `labels=None` plots every key. A missing label prints a warning and is skipped. A missing attribute on a fit prints a warning and skips that series. `relabels` replaces the legend text and must have the same length as the labels actually plotted (`ValueError` otherwise). `styles` is a list of Matplotlib linestyles of that same length (`ValueError` otherwise). `xrange` is `(xmin, xmax)` and rescales y to the data inside the window, with the margin from `autoscale_y`. Extra arguments go to `plot` or `semilogy`.

`DeepFrame.plot` accepts the same arguments except `relabels`.

## plot_fit_comparison and plot_fit_difference

```python
plot_fit_comparison(framework, label1, label2, which=None, figsize=None, dpi=150, xrange=None)
plot_fit_difference(framework, label1, label2, which=None, figsize=None, dpi=150, xrange=None)
```

Both raise `KeyError` if either label is missing. Comparison draws `label1` solid and `label2` dashed. Difference draws `fit1 - fit2` on the overlapping length, using `fit1.time`. `ssq` is the absolute difference on a log axis.

```python
import matplotlib.pyplot as plt
import deepfmkit.core as dfm

ifo = dfm.IfoConfig(ref_arml=0.1, meas_arml=0.2, phi=0.4)
laser = dfm.LaserConfig(fm=1e3, amp=1.0)
laser.set_df_for_m(ifo, 6.0)
sim = dfm.SimConfig("ch0", laser, ifo, f_samp=200e3)
sim.use_exact_physics = False
frame = dfm.DeepFrame(sim_config=sim)
frame.simulate("ch0", n_seconds=0.04, mode="asd")
frame.fit("ch0", n_cycles=20, parallel=False)
ax = frame.plot(which="m")
print(type(ax).__name__, ax.get_ylabel())
plt.close("all")
```

`which="m"` returns one axes, labeled in radians.

## Lower-level helpers

`dfm_axes(figsize=None)` returns `(figure, (ax_psi, ax_phi, ax_m, ax_amp, ax_dc, ax_ssq))` with a shared x axis. The default size is `figsize(2)` and the figure dpi is 300. `FitData.plot` uses this.

`figsize(scale)` returns `[width, height]` in inches. The width is `390 / 72.27 * scale`. The height is the width times `(sqrt(5) - 1) / 2`.

`apply_legend(ax)` draws the legend from `legend_params`. A list of axes uses the last one. It returns the `Legend`, or `None` if there are no labeled artists.

`autoscale_y(ax, margin=0.1)` sets the y limits from the vertices that fall inside the current x limits. `margin` is the fraction of that y span added on both sides. If no vertices are inside the window, the limits are left alone.

`lin_plot(x, y, ax, title, xlabel, ylabel, label, *args, **kwargs)` plots on `ax`. `x=None` plots `y` against its index. `log_plot(...)` is the same with `loglog`, and `x` is required. `stem_plot(...)` draws `vlines` from 0 to `y` in blue and sets the y limits from the data. All three return `ax`.

`time_plot(t_list, y_list, label_list=None, ax=None, xrange=None, title=None, y_label=None, figsize=(12, 4), remove_y_offsets=False, remove_time_offsets=False, *args, **kwargs)` overlays several series. Lengths of `t_list`, `y_list`, and `label_list` must match (`ValueError` otherwise). Dataframes and lists are flattened. `remove_y_offsets` subtracts the mean. `remove_time_offsets` subtracts the first time. `RawData.plot` calls this with both flags `False` and y label `"Voltage(t)"`.

`time_histogram(df, time_key, y_key, time_floor="h", nbins=None, start=None, end=None, format_str="%d/%m/%Y-%H:%M", figsize=(12, 5))` draws a 2-D histogram of a datetime column against `y_key`. `time_floor` is a pandas offset alias (`"h"`, `"d"`, and the rest that `Series.dt.floor` accepts). `nbins=None` uses the number of unique y values. `start` and `end` are inclusive bounds passed to `pandas.to_datetime`. The color scale is logarithmic. The return is `(figure, axes)`.

`ValueError` if the time column cannot be parsed, if the slice is empty, if flooring leaves no timestamps, or if `nbins` cannot be taken from an empty set of y values.

`asd_plot(f_list, asd_list, label_list=None, title=None, unit=None, psd=False)` draws log-log spectra and returns the axes. `psd=True` plots `sqrt` of each array and still labels the axis as an ASD. `unit=None` becomes `"A"`, so the default y label is `A/sqrt(Hz)`. A label list of the wrong length raises `ValueError`. Missing labels become `"Spectrum 1"`, `"Spectrum 2"`, and so on.

`plot_signal_harmonics(phi, psi, m, C, N=10, figsize=(3.5, 3.5), dpi=150, ax=None, ylim=None)` draws a polar stem of

```
alpha_n = 2 * C * jv(n, m) * cos(phi + n * pi / 2) * exp(-1j * n * psi)
```

for `n = 1 ... N`. `phi`, `psi`, and `m` are radians. `C` is the amplitude scale, in volts in the call from `SimConfig` (`laser.amp * visibility`). `ylim` sets the radial limit. The return is the polar axes.

`plot_signal_harmonics_vs_phi(psi, m, C, N=5, phi_range=linspace(0, 2*pi, 200))` plots the real and imaginary parts of that amplitude against `phi_range` and returns the axes. `SimConfig.plot_harmonics` and `plot_harmonics_vs_phi` call these two.
