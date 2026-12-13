# DeepFMKit

DeepFMKit builds a deep-frequency-modulation interferometer in software and reads it back. You set the laser and the two arm lengths, generate the photodetector voltage, and fit that voltage for the modulation depth, the interferometric phase, and the signal amplitude.

`import deepfmkit` exposes `__version__` only. The classes live in the submodules. `import deepfmkit.core` is the usual entry point, and it loads Matplotlib.

## Install

```bash
pip install deepfmkit
```

Python 3.9 or newer. The installed package depends on NumPy, SciPy, pandas, Matplotlib, Numba, and tqdm.

## A complete fit

This record is the ideal cosine interferometer, with no added noise. The sampling rate is an integer multiple of the modulation frequency, which keeps the fit buffers aligned with the modulation cycles. `use_exact_physics` is left `False` so the voltage is the closed-form signal. The default `True` runs the time-of-flight model described in the [physics](reference/physics.md) notes.

```python
import deepfmkit.core as dfm

ifo = dfm.IfoConfig(ref_arml=0.10, meas_arml=0.15, phi=0.4)
laser = dfm.LaserConfig(fm=1e3, amp=1.0, psi=0.2)
laser.set_df_for_m(ifo, 6.0)

sim = dfm.SimConfig("ch0", laser_config=laser, ifo_config=ifo, f_samp=200e3)
sim.use_exact_physics = False

frame = dfm.DeepFrame(sim_config=sim)
frame.simulate("ch0", n_seconds=0.2, mode="asd", trial_num=1)
fit = frame.fit("ch0", method="nls", n_cycles=20, parallel=False)

print(sim.m)
print(fit.amp.mean(), fit.m.mean(), fit.phi.mean(), fit.psi.mean(), fit.dc.mean())
```

`set_df_for_m` chooses the laser frequency deviation `df` so the modulation index on this 5 cm optical-path difference is 6 rad. `simulate` stores the voltage in `frame.raws["ch0"]`. `fit` stores a `FitData` object under `frame.fits["ch0_nls"]` and returns it. With these inputs the means come back as amplitude 1 V, modulation depth 6 rad, interferometric phase 0.4 rad, modulation phase 0.2 rad, and DC offset 1 V.

`fit.time` is in seconds. `fit.m` is in radians. `fit.phi` and `fit.psi` are in radians, with `phi` wrapped into `[-pi, pi]`. `fit.amp` and `fit.dc` are in the same units as `laser.amp`.

```python
import matplotlib.pyplot as plt

frame.plot(which=["phi", "m", "amp"])
plt.show()
```

## Reference

The [reference](reference/index.md) records the public functions and classes: what a call does, what the arguments mean, what comes back, and which errors the code raises.

[Repository](https://github.com/mdovale/DeepFMKit) · [PyPI](https://pypi.org/project/deepfmkit/) · [Paper](https://doi.org/10.1016/j.cpc.2025.109934)
