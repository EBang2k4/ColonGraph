# SC16_v6_clean_plus: source and protocol audit

Parent: `/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-clean-unified`.
Task: `docs/task_specification_clean_plus.md`. Source is an isolated copy; parent code and completed results remain available.

## Unified protocol and exact refinements

The same gamma-controlled functions run on both scenes. Gamma is evaluated once after 100 completed coarse Adam updates from TRAIN depth, `1/(1+r_100**4)`. No TEST information selects topology, schedules, masks, or hyperparameters. No old checkpoint is used for fresh training.

| Component | clean_unified | clean_plus |
|---|---|---|
| Normalized depth | .25 -> .005 at 8k..22k for both endpoints | `.25-.245*(1-gamma)*ramp(8k,22k)`; gamma1 stays .25 |
| Raw depth | gamma*.30*ramp(6k,10k) | gamma*(.15+.20*ramp(6k,10k))*reset_recovery; .35 held after10k |
| Tail depth | gamma*.05*ramp(6k,10k) | gamma*.06*ramp(6k,10k); held |
| Flatness | gamma*.0005*ramp(6k,10k) | `(1-gamma)*.001+gamma*(.0005+.0003*ramp(6k,10k))` from Fine1 |
| Boundary factor | Micro only | same existing factor also scales U8 displacement and J8 residual logits |
| EMA after Adam | .002 | `.002*(1-gamma)+.004*gamma` |
| M2 | .01*(E_node+E_micro+E_canon) | `.01*((1+.6*gamma)*(E_node+E_canon)+E_micro)` |
| Geometry base | 2400 deterministic FPS | 2000 deterministic FPS for both scenes, explicitly allowed in adjustment4 |
| Appearance | 2000 fixed FPS K4, 96-wide top32 gate | retained |
| RGB metric endpoint after10k | (L1,Charb,DSSIM,MSE)=(0,.8,.15,3) | `(0,.8-.25*t,.18,3+2*t)`, t=ramp(10k,30k) |
| Fold RGB | none | `.03*gamma*ramp(10k,11k)*L1` on top10% TRAIN input-depth-gradient pixels |

## Ordering and implementation decisions

- Coarse remains 100 completed Adam updates using native Euclidean16. Canonical Adam moments are preserved into Fine1. Coarse does not use flat/raw/tail/fold additions.
- Opacity reset is after Adam at steps3000,6000,9000. The loss at the reset step still sees pre-reset opacity and uses the preceding recovery state. The loss at reset+1 gets 1/400 of raw weight; reset+400 reaches full raw weight. Tail and flatness are not suppressed by reset recovery, as specified. Restore remains after Adam10000.
- Geometry2000FPS is supported by the dynamic-size G3/J8 code; no requirement fixes 2400 nodes. This choice is shared across both scenes and is not selected using TEST results. It is a topology change as authorized by adjustment4, so this experiment is not a pure coefficient ablation.
- G3@2000 still performs native K4 repair; J8@5000 retains connected candidates, IDW prior and learned logits/KL. U8@10000 retains the native selector and150 controllers. Frozen PCA48 SC16 and the independent appearance graph are unchanged after coarse.
- The TRAIN-only boundary scan runs after Adam10000. `b=(1-gamma)+gamma*native_factor` with native factor1 outside, .15 for count>=3 inside, 0 for count<3 inside. Quantile/radial membership is retained exactly from clean_unified.
- J8 uses `softmax(log(prior)+b*delta)` in every consumer (forward and KL). The factor is a persisted buffer, included in exact model digest. Candidate IDs, IDW priors and learned delta parameters are not overwritten. For b=0, weights equal the prior; gradients into that row of delta are zero.
- U8 correction is multiplied by the same persisted Micro gate before adding to positions and before recording E_node. Macro translations remain undamped. Native Micro/U8 handshake remains unchanged.
- The fold mask uses fixed supplied TRAIN depth and valid pixels, adjacent absolute gradients, stable pixel-ID ties, and selects floor10% (at least1 if valid). It uses the same mask algorithm as TEST diagnostics. The TRAIN mask is cached per camera; no rendered depth or TEST data enters mask selection.
- Raw loss retains the installed main-flow normalized-by-max-depth Charbonnier error. Tail retains detached90..99% selection. Flatness is mean(exp(2*minimum dynamic log-scale)). No extra depth-gradient loss is added.
- Gamma0 RGB, sampler and Micro schedules remain unchanged. Gamma~0 still receives always-active flatness. All inherited opacity, LR, color, TV and sampler rules remain.

## Validation and reporting

Unit tests cover schedule endpoints/interpolation, reset order, raw/tail gradients, M2 gradient scaling, J8 gate and exact reload, fold mask/loss gradients, EMA order, native SC16/G3/J8/U8 checks. Fresh smoke runs on both GPUs execute100 coarse plus12 optimizer steps across all stage milestones; their metrics are diagnostics, not final results. Exact cold checkpoint loading verifies model/Adam/boundary state, geometry2000/appearance2000/U8=150, frozen SC16, and TRAIN/TEST render consistency.

Full pipeline uses Miniconda, seed0,100 coarse+30000 fine, separate GPUs, exact cold reload, all TRAIN PSNR, all TEST RGB/depth/fold metrics, DynamicColon TEST geometry, render export, full-TEST FPS/CUDA_FPS, training time and peak allocated VRAM. Comparison reports include clean_unified and historical reports with source provenance. Historical unavailable checkpoints are never reconstructed as measured evidence. Targets are evaluated, not assumed; no gain is guaranteed by the schedule changes.

Task's numeric geometry goals: CH<=.068, CH_GT_to_pred<=.044, HD95<=.55, HD95_pred_to_GT<=.23; CH_pred_to_GT~.014 is reported against .014 as an aspirational check. Retain prior clean Depth_MSE_raw<=.025 check. Report TEST/Fold changes separately for both scenes. C3VD raw depth is an estimated prior and is labelled accordingly; no CH/HD95 is invented there.
