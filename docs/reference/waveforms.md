# Waveforms

`deepfmkit.waveforms` builds the unitless frequency-modulation shape `g`. `LaserConfig` calls `waveform_func(omega * t + psi, **waveform_kwargs)` and integrates `g` to a phase. Every function takes that phase axis in radians and returns an array of the same shape.

`cosine` and `sine` are `cos` and `sin` of the phase. `cosine` is the default on `LaserConfig`. The exact-physics engine has a closed form for `cosine` and for `shd`. Other functions take the numerical integral.

`shd(t_phase, distortion_amp=0.0, distortion_phase=0.0)` returns `cos(t_phase) + distortion_amp * cos(2 * t_phase + distortion_phase)`. `distortion_amp` is the second-harmonic amplitude relative to a fundamental of 1. `distortion_phase` is in radians. `StandardDFMIExperimentFactory` always passes those two keywords, so this is the waveform that factory is set up to drive.

`triangle_wave(t_phase, width=0.5)` is `scipy.signal.sawtooth`. `width` is the fraction of the cycle at which the ramp peaks, in `[0, 1]`. `width=0.5` is a symmetric triangle from -1 to 1.

`square_wave(t_phase, duty=0.5)` is `scipy.signal.square`. `duty` is the fraction of the period spent positive, in `[0, 1]`. The values are -1 and 1.

`dfm_like_wave(t_phase, harmonics=None)` starts from `cos(t_phase)` and adds `amp * cos(n * t_phase)` for each `n > 1` in the dict. `harmonics=None` uses `{2: 0.1, 3: 0.05}`. Keys equal to 1 are ignored.

`dfm_wave(t_phase, m=1.0, phi=0.0)` returns `cos(phi + m * cos(t_phase))` with the mean removed and the peak scaled to 1. If the peak is below `1e-9`, the AC waveform is returned unscaled. `m` and `phi` describe that inner cosine. They are not the interferometer's own `m` and `phi` unless you set them that way.

```python
import numpy as np
from deepfmkit import waveforms

phase = np.linspace(0, 2 * np.pi, 8, endpoint=False)
print(waveforms.cosine(phase)[0])
print(waveforms.shd(phase, distortion_amp=0.1, distortion_phase=0.0)[0])
print(waveforms.dfm_like_wave(phase, harmonics={2: 0.25})[0])
print(waveforms.square_wave(phase)[0])
```

At phase 0, `cosine` is 1, `shd` is 1.1, `dfm_like_wave` with a 0.25 second harmonic is 1.25, and `square_wave` is 1.
