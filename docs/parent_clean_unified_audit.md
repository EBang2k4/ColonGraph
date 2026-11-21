# SC16_v6_clean_unified: installed-source mapping

This is an isolated copy of `ColonGraph-Stage18B-SC16-v5-refine`, not a v6.4..v6.12
fork. Original source hashes are saved in `installed_v5_refine_source_hashes.json`.
The quoted v5_refine/v6.2 historical metrics are user-supplied references; their original
checkpoints are unavailable. Architecture/code parity alone cannot reproduce those scores.

## Important distinction in the installed source

Installed `train.py` first runs a separate binary gate probe and can dispatch to either
`baseline/training.py` or `baseline/metric_training.py`. The latter uses2000 nodes,
99 coarse Adam steps plus gradient handoff, a64-wide network, EMA.003, and late metric
losses. These are different from the main2400-node/EMA.002/6k..10k flow described in the task.
This implementation follows `baseline/training.py` and `baseline/unified.py`, with the
explicit overrides below. There is one entrypoint, no binary gate/restart, and no modality
switch in model topology, objective, schedule, Micro, sampler or boundary policy.

| Parameter | Installed main flow | Clean unified |
|---|---|---|
| Coarse |100 forward/backward +100 Adam, Euclidean16 .01|same|
| Canonical Adam |preserve100-step moments, clear gradients|same|
| Geometry nodes |2000 FPS +400 importance|**2400 deterministic FPS**, explicit task override|
| Appearance |2000 fixed FPS K4|same; independent immutable graph|
| SC16 |PCA48 candidates, PCA16 normals,16 selected surface edges|exact same source; built once after coarse|
| G3@2k |native trajectory-gated graph + minimal K4 repair|exact source retained|
| J8@5k |spatial-only connected expansion, learned logits, KL .01|exact source retained; ramp5000..6000|
| U8@10k |native frozen TRAIN selector, up to150 controllers|same selector; assert150 admitted|
| Trunk |37→96→96 in main;64-wide alternate branch|96-wide, top32 activation multiplier1−gamma after each hidden layer; exact bypass below1e-6|
| EMA/M2 |EMA .002, .01(E_node+E_micro+E_canon)|exact same source; after each Adam step; no overwrite|
| Gate |binary scale gate and branch restart|once after100 completed coarse steps; rational1/(1+r100^4)|
| Normalized depth |gamma0:.25→.005 at8k..22k; gamma1:.25 constant|common .25→.005 at8k..22k; multiplier1 on both scenes|
| Raw depth |.30*linear ramp6k..10k in gamma1|same formula/base coefficient, multiplied by gamma|
| Tail depth |.05*linear ramp6k..10k in gamma1|same detached90–99% quantile selection, multiplied by gamma|
| Flatness |main .001(gamma0)/.0005(gamma1), always active|gamma*.0005*ramp6k..10k, held to30k; explicit task schedule alignment|
| RGB |v5 Charb/DSSIM/MSE vs metric L1≤10k, then.8/.15/3|linear interpolation of native endpoint weights|
| Sampler |v5 .5 uniform+.5 clipped error EMA; alternate metric uniform|linear probability interpolation at every fine step; with replacement, no queue|
| Boundary@10k |alternate native low-count15% ∪ radial-outer15%|same mask; gamma-interpolated factors1→.15 for count≥3,1→0 otherwise|
| LR floor |v5 .12 vs refine .06|.12−.06*gamma; cosine15k..30k|
| Position LR final after10k |4e-6 vs1.6e-6|linear interpolation|
| TV |v5 config0 vs metric .001≤10k/.0005 later|linear interpolation|
| Color variance |config1e-5 vs metric late1e-4|linear interpolation after10k|
| Opacity |native metric reset3k6k9k/restore10k|gamma-interpolated reset/restore after Adam, moment damping by1−gamma|

## Gate and depth equations

On every TRAIN camera after coarse100, render the static coarse model and compute median
`abs(pred_depth−input_depth)/(input_depth+1e-4)` on finite positive input depth>1e-3.
`r100` is the median of those frame medians. `gamma=1/(1+r100**4)` is saved once. No
TEST image/depth, GT PLY, prior checkpoint or dataset name enters gate computation.

Common normalized weight is `.25−.245*clamp((k−8000)/14000,0,1)`. The full term is
`weight*mean(abs(clamp(pred/pred.max,0,1)−clamp(gt/gt.max,0,1)))`, including max autograd.
It is not multiplied by1−gamma. This chooses the common v5 schedule proposed during
implementation; the installed metric endpoint's constant.25 schedule is explicitly
not claimed to be identical.

With `A=clamp((k−6000)/4000,0,1)`, raw depth is
`gamma*.30*A*mean(sqrt((abs(pred−gt)/gt.max)**2+1e-8))`, matching installed main-flow
normalization/epsilon placement. Tail is `gamma*.05*A*mean(error[Q90≤error≤Q99])`.
Flatness is `gamma*.0005*A*mean(exp(2*min(log_scale_dynamic)))`. Coarse has no raw/tail/flatness.
All three metric coefficients are held after10k; there is no late release.

## Remaining gamma interpolation

RGB weights have order `(L1,Charb,DSSIM,MSE)`. At gamma0 they are
`(0,.8−.55*t,.2,2+8*t)`, t=clamp((k−10000)/20000,0,1). At gamma1 they are
`(1,0,0,0)` through10k, then `(0,.8,.15,3)`. This preserves the native10k metric endpoint
handoff; the task did not request a new RGB handoff schedule.

Micro uses parameter interpolation: start6000→10000, duration4000→2000, cap.004→.0025,
and reliability `.25+.75*v_norm`→`.15+.85*v_norm²`. This follows the installed main
Tri-Head's `set_metric_mode`, not the separate alternate MetricTriHead's .002 cap.
Boundary scaling is `(1−gamma)+gamma*native_factor`. Thus low-count boundary particles
on transverse retain a small positive factor when gamma is below1; no quantile-only hard
lock is added. Appearance K4 stays fixed while geometry K4 undergoes native G3 repair.

Sampler probabilities are `(1−gamma)*p_v5+gamma/N`, with
`p_v5=.5/N+.5*clipped_frame_loss_ema/sum(clipped_frame_loss_ema)` after2k; before2k uniform.
EMA decay .95, residual weights capped at2.5x mean before normalization. Draws are with
replacement and remain in TRAIN only. No100% shuffled queue, new RNG reset, or coarse probe restart.

## Removed experimental paths and reproducibility

No front/trusted co-motion, particle propagation, blind guard, Macro damping, node-level
10-channel gate, importance-selected nodes, absolute Macro magnitude loss, covariance
transport, EyeLight or frame0 ray projection participates in this model. Standard native
Macro→Micro→Harmonic forward and M2 remain unchanged. Node gate and appearance channel
gate are different: only the requested appearance channel gate exists.

Each new checkpoint saves raw Gaussian tensors, immutable xyz100, canonical Adam, networks,
G3/J8/U8, SC16 EMA, boundary statistics, frame sampler and RNG. Fine iterations count actual
Adam updates1..30000 after100 coarse updates. Source manifest is frozen before full runs.

The gamma1 gated96-wide trunk has64 active channels; its initialization is generated in
96-wide tensors and is not bitwise identical to a separately initialized64-wide network.
Changing geometry from importance nodes to FPS and sharing the normalized schedule also
changes optimization. Historical score preservation is a target, not an identity guarantee.

Full evaluation uses all TEST frames and all TRAIN frames for TRAIN PSNR. DynamicColon
CH is the sum of directional mean squared NN distances; HD95 is max directional95th
percentile per frame, then averaged. Native positive-opacity Gaussian sampling is retained;
no TEST visibility filtering or point removal. C3VD depth metrics are prior errors, not
calibrated physical GT. FPS/CUDA_FPS use all TEST views; reported peak VRAM is training
PyTorch peak allocation, with inference peak recorded separately.
