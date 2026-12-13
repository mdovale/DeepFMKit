# Experiments

`deepfmkit.experiments.Experiment` runs many simulate-and-fit trials. Each trial builds a `LaserConfig` and an `IfoConfig` from a factory, simulates in `"asd"` mode, fits, and keeps the mean of the fit columns. The trials run in a `multiprocessing.Pool`.

The factory and every stochastic generator have to be picklable. A function defined inside another function, and a lambda defined there, will fail when the pool starts. Put them in an importable module, or use `functools.partial` on a module-level function. The same restriction is why the factory is a class and not a closure. In a script, call `run` under `if __name__ == "__main__"`. The pool imports the main module in each worker, and without that guard the import starts another pool.

`DeepFrame.fit` inside a trial is forced to `parallel=False` for `"nls"` and `"ekf"`, so a worker does not start its own pool. `"iekf"` has no process pool.

## Experiment

```python
from deepfmkit.experiments import Experiment

experiment = Experiment(description="Unnamed Experiment", filename=None, seed=None)
```

`filename` unpickles a previous `results` dict. `seed` is passed to `numpy.random.seed` at the start of `run`.

| Attribute | Default | Meaning |
|-----------|---------|---------|
| `n_trials` | `1` | Monte Carlo repeats at each grid point |
| `n_cycles` | `10` | Modulation cycles simulated, and the fit buffer length |
| `f_samp` | `200000` | Sample rate in hertz for every trial |
| `results` | `None` | Filled by `run` or `load_results` |

There is no `n_fit_cycles_per_trial` attribute. The worker reads `n_cycles`.

Call `set_config_factory` before `add_axis`, `set_static`, and `add_stochastic_variable`. Those three reject a name the factory did not declare, with `ValueError` listing the expected names. If you add parameters first, the check is skipped and only a warning is logged.

`set_config_factory(factory)` requires an `ExperimentFactory` instance (`TypeError` otherwise) and stores `factory._get_expected_params_keys()`.

`add_axis(name, values)` stores `np.asarray(values)`. `set_static(params)` copies a dict of constants. `add_stochastic_variable(name, generator_func, depends_on=None)` stores a zero-argument callable, or a one-argument callable when `depends_on` names another parameter. `depends_on` is checked against the factory's names too.

`add_analysis(name, fitter_method, result_cols=None, fitter_kwargs=None)` appends one analysis. `fitter_method` is `"nls"`, `"ekf"`, `"iekf"`, or the special name used below. `result_cols` selects dataframe columns. `None` keeps every column present in the trial means. `fitter_kwargs` is passed to `DeepFrame.fit` after the worker overwrites `method`, `label`, `n_cycles`, `parallel` (for `"nls"` and `"ekf"`), and the initial guesses. The guesses are the simulated truth: `init_a = laser.amp`, `init_m = sim.m`, `init_phi = ifo.phi`, `init_psi = laser.psi`.

An analysis whose `name` is `"groundtruth"` does not fit. It records `m`, `phi`, `psi`, and `amp` from the simulated channel.

`run(n_cores=None, filename=None)` returns the results dict and stores it on `self.results`. `n_cores` defaults to `os.cpu_count()`. `filename` also pickles the dict. `ValueError` if no factory is set. With no axes, the run still executes `n_trials` trials at the static parameters, as long as `n_trials > 0`. `n_trials = 0` produces no jobs.

Each trial asks the factory for `laser_config` and `main_ifo_config`, and uses `witness_ifo_config` when that key is present. The simulation length is `n_cycles / fm` seconds when `f_samp / fm` is an integer, because the worker takes `R = int(f_samp / fm)` samples per cycle. `use_exact_physics` stays at the `SimConfig` default `True`. Noise levels are whatever the factory wrote onto the configs. The default configs are noiseless.

The results dict looks like this:

```
results["axes"][axis_name]                         # the arrays you passed
results[analysis_name][column]["all_trials"]       # shape (*axis_lengths, n_trials)
results[analysis_name][column]["mean"]             # nanmean over trials
results[analysis_name][column]["std"]
results[analysis_name][column]["min"]
results[analysis_name][column]["max"]
results[analysis_name][column]["worst"]            # sample farthest from the mean
```

Non-numeric columns get `dtype=object` and their summary entries are `None`. With no axes, `all_trials` has shape `(n_trials,)`.

`save_results(filename)` pickles `results`. `RuntimeError` if `run` has not stored any. `load_results(filename)` replaces `results` with the pickle. A missing file raises `FileNotFoundError` from `open`.

`get_params_for_point(axis_idx)` rebuilds the static and axis values at one grid index, plus one draw of each stochastic variable under `numpy.random.seed(0)`. An `int` index is accepted for a single axis. A tuple is required when there are several. `ValueError` if the tuple length does not match the number of axes. The draw is deterministic for a given index. The original NumPy random state is restored.

```python
import numpy as np
from deepfmkit.experiments import Experiment
from deepfmkit.factories import VairableAmplitudeOffset

experiment = Experiment(description="Two amplitudes", seed=1)
experiment.set_config_factory(VairableAmplitudeOffset(opd_main=0.1))
experiment.n_cycles = 10
experiment.f_samp = 200e3
experiment.n_trials = 1
experiment.add_axis("nominal_amplitude", np.array([1.0, 1.5]))
experiment.set_static({"m_main": 5.0, "amplitude_offset": 0.0})
experiment.add_analysis(
    name="NLS_Fit",
    fitter_method="nls",
    result_cols=["amp", "m"],
    fitter_kwargs={"n_harmonics": 8},
)
results = experiment.run(n_cores=1)
print(results["NLS_Fit"]["amp"]["mean"])
print(results["NLS_Fit"]["m"]["mean"])
```

`amp` means are 1.0 and 1.5. `m` means are 5 at both points. The class name `VairableAmplitudeOffset` is spelled that way in the module.

## Factories

`ExperimentFactory` is abstract. A subclass implements `__call__(params) -> dict` and `_get_expected_params_keys() -> set`. The dict must include `laser_config` and `main_ifo_config`. Include `witness_ifo_config` to simulate a witness. `params` contains the axis, static, and stochastic values for that trial, plus `_exp_point_idx` and `_exp_trial_idx`.

`StandardDFMIExperimentFactory(waveform_function, fm=1e3, opd=0.1)` builds one laser and one interferometer. The constructor docstring calls the path argument `opd_main`; the parameter is `opd`. `TypeError` if `waveform_function` is not callable. `ValueError` if `fm <= 0` or `opd <= 0`.

Declared names: `fm`, `m_main`, `psi`, `phi`, `distortion_amp`, `distortion_phase`. `__call__` requires `m_main`. The others are optional (`psi` and `phi` default to 0, the distortion amplitudes default to 0). The laser's modulation frequency is the constructor argument `fm`. A value stored under the parameter name `fm` is not read.

The reference arm is 0.1 m and the measurement arm is `0.1 + opd`. `df` is `m_main * c / (2 * pi * opd)`. The waveform is stored with `waveform_kwargs` `{"distortion_amp", "distortion_phase"}` always. The function must accept those two keywords. `waveforms.shd` does. `waveforms.cosine` does not, and the simulation then raises `TypeError` when it calls the waveform.

`VairableAmplitudeOffset(opd_main=0.1)` declares `m_main`, `nominal_amplitude`, and `amplitude_offset`, and `__call__` requires all three. `laser.amp` is `nominal_amplitude + amplitude_offset`. The arms are 0.1 m and `0.1 + opd_main`. `df` follows `m_main` and `opd_main`. `ValueError` if `opd_main == 0`. A negative `opd_main` is accepted by the constructor and makes `meas_arml` shorter than `ref_arml`; `SimConfig.m` uses the absolute path difference.

```python
from deepfmkit.factories import VairableAmplitudeOffset

configs = VairableAmplitudeOffset(opd_main=0.1)(
    {"m_main": 5.0, "nominal_amplitude": 1.0, "amplitude_offset": 0.05}
)
print(configs["laser_config"].amp)
print(configs["main_ifo_config"].meas_arml - configs["main_ifo_config"].ref_arml)
```

The amplitude is 1.05 V and the path difference is 0.1 m.
