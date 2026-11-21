# SC16 no_gamma — relative depth experiment

Frozen fork of `SC16_v6_clean_plus` for the EndoMapper/DynamicColon experiment.
Older documents/tests retained in this source tree describe historical variants;
this document, `configs/sc16_no_gamma.json`, and `baseline/training.py` define this run.

## Protocol

- Fresh seed 0: 100 coarse updates, then exactly 30,000 fine updates.
- EndoMapper uses native first TRAIN RGB-D backprojection, without input PLY or old checkpoint. The benchmark DynamicColon adapter instead initializes all vertices from its first GT PLY; C3VD retains its native input-cloud/backprojection behavior. These adapter choices do not change the shared loss or schedules.
- 2,000 FPS geometry nodes and 2,000 fixed appearance nodes. Preserve canonical Adam moments across coarse/fine.
- PCA48 SC16 built once after coarse; G3 at 2,000, spatial J8 at 5,000, native U8 (1..150 admitted controllers) at 10,000. Preserve U8 zero-shock and handshake.
- Full 37→96→96 Tri-Head; no top32 gate. Micro cap `.003*a`, ramp 6k→10k, per-particle reliability `.25+.75*v_norm` from coarse visibility.
- No gamma calibration or gamma-dependent branch in the training path. No boundary scan/damping; compatibility `micro_gate` stays one. No opacity resets, restores, or floor (Adam alone).
- Fine M2 `.01*(E_node+E_micro+E_canon)`, EMA `.002` after Adam.
- Fine RGB: Charbonnier `.8→.4`, D-SSIM `.2`, MSE `2→5`, linear transition 10k→30k.
- Relative depth for coarse and fine: `.25*mean(abs(clamp(D_pred/max_valid(D_pred),0,1)-clamp(D_prior/max_valid(D_prior),0,1)))`. Denominators clamped at `1e-6`; finite valid pixels only. No raw or tail depth term. This normalizes multiplicative scale; it is not shift-invariant.
- Fold RGB `.03*ramp(10k,11k)`; disk flatness `.0008*ramp(2k,5k)`.
- After 2k, sample 75% uniform + 25% residual; EMA `.95`, weights capped at 2.5 times mean.
- Fine color variance `1e-5`, RGB TV zero; J8 KL `.01`, Micro raw `.001`, native U8 coefficient penalty retained.
- XYZ final LR `4e-6*spatial_lr_scale`; no 10k LR replacement; cosine 15k→30k with floor `.1`.

## Checkpoints and evaluation

Only Fine1000 and Fine30000 model checkpoints are saved. Setup graph/statistics `.pth` files are required training artifacts, not extra model snapshots. Cold reload runs after full training for both saved checkpoints. Evaluation covers all TRAIN/TEST frames; TRAIN used only for reporting, never TEST for optimization.

Portable run control is included in `tools/entry.py`; the wrapper `run.sh` activates Miniconda through `activate.sh`. See `README.md` for dataset adapters. Historical six-scene numeric results are in `docs/no_gamma_results.json`.

`tests_no_gamma/test_protocol.py` checks relative-depth behavior/gradients, empty masks, schedules, sampler serialization, all 96 hidden channels, Micro bounds and SC16 EMA.
Historical GPU execution and cold reload passed for the six completed scenes; CPU tests alone do not establish final quality. The wrapper checks both Fine1000 and Fine30000 after training.

Native wall time includes graph construction and the two requested saves; it is not the earlier no-checkpoint-I/O timing benchmark.
