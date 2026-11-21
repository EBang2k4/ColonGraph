# SC16_v5_refine

The gamma0 training path keeps the original v5 equations, RNG/sampling,96-wide
head,2400 geometry nodes,100 coarse Adam updates and EMA=.002. Its core source
files are unchanged from v5_fix; those equations already match original v5 for
gamma0. Cold loading of the existing sigmoid2 checkpoint is verified separately.

A short, isolated v5 coarse100 probe selects gamma from TRAIN-only scale ratio
and median per-view depth error (ratio in[.5,2], error<.50). Training then starts
fresh from the requested seed in a separate process state. The gamma1 run uses
the v4 coarse objective,99 Adam updates plus the last coarse gradient handoff,
2000 FPS nodes,64-wide Tri-Head,uniform random.choice and EMA=.003. The actual
99-update model confirms the gate again. Probe wall time is reported separately;
probe weights are discarded and never loaded as training inputs.

Gamma1 keeps v4 RGB/TV/color/LR schedules, J8, G3, harmonic selector and boundary
construction. The v4 Python RNG reset after J8 is retained. Opacity reset3k/6k/9k
and restore10k remain after optimizer.step, as explicitly requested for v5_fix.
The boundary opacity floor remains the v4 policy.

At fine steps<=10000: normalized depth weight .25,raw/tail/flatness zero.
At steps>10000: keep .25 normalized depth, add .30 raw depth,.03 tail90..99 and
.0003 dynamic-scale flatness. These late weights turn on immediately at10001;
there is no6k..10k ramp. The normalized depth term exactly uses v4's max+epsilon
convention; raw scale uses the same native depth maximum convention.

Micro is zero through10k and ramps10k..12k with cap .002*a. At10k, v4's boundary
mask is built from the union of the lowest15% TRAIN visibility count and radial
outer15% (stable Gaussian ID ties). Inside that mask, vis_count>=3 receives.15
and vis_count<3 receives0; outside it the factor is1. Existing harmonic Micro
attenuation remains. Mask/counts/gates survive cold reload exactly.

Run:
```bash
source activate.sh
python -B train.py -s /path/to/data_transverse -m /fresh/output --seed 0
```

Use `--smoke` for100 coarse passes +12 fine updates spanning all stage changes.
Production evaluation uses all200 TRAIN and200 TEST views, the same v5 evaluator,
fold-mask hashes and native-coordinate CH/HD95 protocol as the previous runs.
Quality thresholds are measured after training; they are not assumed from code.
