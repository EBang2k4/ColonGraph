# SC16_v5_fix

Isolated copy of SC16_v5. The original source and existing runs remain intact.
Selection is automatic using all TRAIN views after the identical 100-step coarse phase:
`gamma = float(0.5 <= scale_ratio <= 2.0 and median_error < 0.50)`.
The CLI fixes aggregation to median. No TEST inputs are used by the gate.

For gamma=0, v5 objective values, gradients, RGB/depth schedules, LR, Micro,
frame sampling, initialization and opacity behavior remain unchanged. Tests
compare these directly with the original source. This is numerical regression
coverage, not a claim that an independent 30k sigmoid2 rerun was performed.

For gamma=1:
- normalized depth weight .25; raw .30 and tail90..99 .05 ramp linearly 6k..10k;
- reset opacity at3k/6k/9k and restore the post-coarse opacity floor at10k,
  always after optimizer.step; no scene-name boundary policy is introduced;
- Micro zero through10k, ramps10k..12k, bound=.0025*a*alpha*(.15+.85*v_norm**2);
- RGB L1 through10k, then .8Charb+.15DSSIM+3MSE; TV .001 then .0005;
- existing cosine LR interval15k..30k, floor .06;
- dynamic-scale flatness coefficient .0005. Coarse remains identical to v5.

The original 50/50 frame sampler, color regularizer, G3, J8, harmonic insertion,
SC16/EMA and Micro raw penalty are retained. Micro mode is restored from saved
gamma on checkpoint load; gamma0 state_dict buffers remain identical to v5.

Run fresh seed0:
```bash
source activate.sh
python -B train.py -s /path/to/data_transverse -m /new/output --seed 0
```

Validation: `python -B -m unittest discover -s tests -v` plus real-data smoke
and cold reload. Complete evaluation uses all200 TEST and200 TRAIN views,
the unchanged v5 evaluator with CH/HD95, followed by six streaming videos.
