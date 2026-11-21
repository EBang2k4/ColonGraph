# SC16_v6_8 — fresh seed 0

100 coarse + 30,000 fine Adam updates. TRAIN only optimization; full TEST evaluation. One gamma-controlled protocol.

## Full metrics

| Metric | transverse | sigmoid2 |
|---|---:|---:|
| TRAIN_PSNR | 42.92000165939331 | 29.6233399406312 |
| TEST_PSNR | 31.796907110214235 | 29.166713661617703 |
| TRAIN_TEST_PSNR_gap | 11.123094549179072 | 0.4566262790134985 |
| Fold_RGB_PSNR | 27.40499895095825 | 30.503123336368137 |
| SSIM | 0.9472124010324479 | 0.7534547729624642 |
| LPIPS_A | 0.22908495791256428 | 0.3696383879416519 |
| LPIPS_V | 0.3522391936182976 | 0.40279578003618455 |
| Depth_MSE_raw | 0.03712198525900021 | N/A |
| Depth_MSE_normalized | 0.0004756831022132246 | 0.009501192227212919 |
| Fold_Depth_RMSE | 0.36643683262169363 | N/A |
| Fold_Depth_RMSE_normalized | 0.041189089436084035 | 0.15875875328977904 |
| Prior_Depth_MSE_raw | N/A | 16415.528767903645 |
| Prior_Fold_Depth_RMSE | N/A | 218.43525483873157 |
| CH | 0.09786759192060906 | N/A |
| CH_pred_to_GT | 0.03151829064218406 | N/A |
| CH_GT_to_pred | 0.06634930127842502 | N/A |
| HD95 | 0.6617329595874591 | N/A |
| HD95_pred_to_GT | 0.3690095127524274 | N/A |
| HD95_GT_to_pred | 0.6617329595874591 | N/A |
| FPS | 71.23729092450816 | 49.2931777943908 |
| CUDA_FPS | 72.24098349128015 | 50.12549646966524 |
| peak_VRAM_MiB | 1374.68310546875 | 1743.03076171875 |
| training_wall_seconds | 4169.513142849988 | 5517.193243501999 |
| gamma_auto | 0.99951955488659 | 2.9279221580885238e-12 |
| boundary_count | 55929 | 108146 |
| blind_locked_count | 30000 | 55342 |
| truly_blind_count | 27046 | 55341 |
| admitted_count | 25929 | 52804 |

## transverse — v6_8_requested

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 31.796907 | >= 34.5 | False |
| Fold_RGB_PSNR | 27.404999 | >= 29.26 | False |
| CH | 0.097868 | <= 0.064 | False |
| CH_pred_to_GT | 0.031518 | <= 0.028 | False |
| CH_GT_to_pred | 0.066349 | <= 0.049 | False |
| HD95 | 0.661733 | <= 0.56 | False |
| HD95_pred_to_GT | 0.369010 | <= 0.3 | False |
| HD95_GT_to_pred | 0.661733 | <= 0.54 | False |

## transverse — historical_secondary

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| Depth_MSE_raw | 0.037122 | <= 0.025 | False |
| Depth_MSE_normalized | 0.000476 | <= 0.00031 | False |

## sigmoid2 — v6_8_requested

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 29.166714 | >= 29.22 | False |
| Fold_RGB_PSNR | 30.503123 | >= 30.55 | False |

## sigmoid2 — historical_secondary

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| Fold_RGB_PSNR | 30.503123 | >= 30.57 | False |
| LPIPS_A | 0.369638 | <= 0.348 | False |

## Compared with measured prior runs

| Scene | Baseline | Metric | Before | v6.8 | Delta |
|---|---|---|---:|---:|---:|
| transverse | v6.4 J8 | TEST_PSNR | 34.639143 | 31.796907 | -2.842236 |
| transverse | v6.4 J8 | Fold_RGB_PSNR | 29.626701 | 27.404999 | -2.221702 |
| transverse | v6.4 J8 | LPIPS_A | 0.247252 | 0.229085 | -0.018167 |
| transverse | v6.4 J8 | Depth_MSE_raw | 0.026432 | 0.037122 | +0.010690 |
| transverse | v6.4 J8 | Depth_MSE_normalized | 0.000616 | 0.000476 | -0.000140 |
| transverse | v6.4 J8 | CH | 0.373947 | 0.097868 | -0.276080 |
| transverse | v6.4 J8 | CH_pred_to_GT | 0.324437 | 0.031518 | -0.292918 |
| transverse | v6.4 J8 | CH_GT_to_pred | 0.049511 | 0.066349 | +0.016838 |
| transverse | v6.4 J8 | HD95 | 1.460937 | 0.661733 | -0.799204 |
| transverse | v6.4 J8 | HD95_pred_to_GT | 1.460937 | 0.369010 | -1.091928 |
| transverse | v6.4 J8 | HD95_GT_to_pred | 0.539095 | 0.661733 | +0.122638 |
| transverse | v6.6 | TEST_PSNR | 33.642429 | 31.796907 | -1.845522 |
| transverse | v6.6 | Fold_RGB_PSNR | 28.121242 | 27.404999 | -0.716243 |
| transverse | v6.6 | LPIPS_A | 0.275996 | 0.229085 | -0.046911 |
| transverse | v6.6 | Depth_MSE_raw | 0.060726 | 0.037122 | -0.023604 |
| transverse | v6.6 | Depth_MSE_normalized | 0.000794 | 0.000476 | -0.000319 |
| transverse | v6.6 | CH | 0.809442 | 0.097868 | -0.711574 |
| transverse | v6.6 | CH_pred_to_GT | 0.769790 | 0.031518 | -0.738271 |
| transverse | v6.6 | CH_GT_to_pred | 0.039652 | 0.066349 | +0.026697 |
| transverse | v6.6 | HD95 | 2.051240 | 0.661733 | -1.389507 |
| transverse | v6.6 | HD95_pred_to_GT | 2.051240 | 0.369010 | -1.682230 |
| transverse | v6.6 | HD95_GT_to_pred | 0.496729 | 0.661733 | +0.165004 |
| transverse | v6.7 | TEST_PSNR | 34.593518 | 31.796907 | -2.796611 |
| transverse | v6.7 | Fold_RGB_PSNR | 29.709284 | 27.404999 | -2.304285 |
| transverse | v6.7 | LPIPS_A | 0.238420 | 0.229085 | -0.009335 |
| transverse | v6.7 | Depth_MSE_raw | 0.027698 | 0.037122 | +0.009424 |
| transverse | v6.7 | Depth_MSE_normalized | 0.000348 | 0.000476 | +0.000128 |
| transverse | v6.7 | CH | 0.851887 | 0.097868 | -0.754019 |
| transverse | v6.7 | CH_pred_to_GT | 0.815641 | 0.031518 | -0.784123 |
| transverse | v6.7 | CH_GT_to_pred | 0.036246 | 0.066349 | +0.030104 |
| transverse | v6.7 | HD95 | 2.299794 | 0.661733 | -1.638061 |
| transverse | v6.7 | HD95_pred_to_GT | 2.299794 | 0.369010 | -1.930785 |
| transverse | v6.7 | HD95_GT_to_pred | 0.474178 | 0.661733 | +0.187555 |
| sigmoid2 | v6.4 J8 | TEST_PSNR | 29.196771 | 29.166714 | -0.030057 |
| sigmoid2 | v6.4 J8 | Fold_RGB_PSNR | 30.535785 | 30.503123 | -0.032661 |
| sigmoid2 | v6.4 J8 | LPIPS_A | 0.367822 | 0.369638 | +0.001817 |
| sigmoid2 | v6.4 J8 | Depth_MSE_normalized | 0.008766 | 0.009501 | +0.000735 |
| sigmoid2 | v6.6 | TEST_PSNR | 29.285537 | 29.166714 | -0.118824 |
| sigmoid2 | v6.6 | Fold_RGB_PSNR | 30.494531 | 30.503123 | +0.008592 |
| sigmoid2 | v6.6 | LPIPS_A | 0.364409 | 0.369638 | +0.005230 |
| sigmoid2 | v6.6 | Depth_MSE_normalized | 0.010206 | 0.009501 | -0.000705 |
| sigmoid2 | v6.7 | TEST_PSNR | 29.266947 | 29.166714 | -0.100233 |
| sigmoid2 | v6.7 | Fold_RGB_PSNR | 30.558731 | 30.503123 | -0.055607 |
| sigmoid2 | v6.7 | LPIPS_A | 0.366862 | 0.369638 | +0.002776 |
| sigmoid2 | v6.7 | Depth_MSE_normalized | 0.008839 | 0.009501 | +0.000662 |

## Protocol and interpretation

Exact native v6.4 G3 K4 repair at 2k and J8 at 5k; no 10-channel node gate. SC16 IDs/weights and appearance K4 stay frozen. Raw/tail/flatness are zero through 10k; cosine ramp to .30/.04/.0005 times gamma at11500 and hold. EMA .005 has no10k overwrite.
Forensic guard from Fine1: .01*((1+9*gamma)*(E_node+E_canon)+E_micro)+.001*gamma*mean(||Macro+Harmonic||²). It addresses unobserved extrapolation and the translation nullspace of edge smoothing. These coefficients are an experimental choice, not a proven optimal value or a hard motion bound.
The v6.7 RGB, sampler, boundary, top32 attenuation, opacity and coarse handoff remain as installed. No dataset-name branch was added to the objective. No TEST cloud, outlier ID or historical checkpoint enters training.
CH is the sum of mean squared nearest-neighbor distances; HD95 is the larger directional95th percentile per frame, then average across TEST. All positive-opacity Gaussian samples remain included. C3VD depth is a monocular prior. Physical millimetres are not verified. FPS is render-only; VRAM is training PyTorch peak allocated. Independent workloads may affect speed.

## Pre-training forensic audit

# SC16_v6_8 — pre-training forensic audit

## Evidence and unavailable baselines

Audited the installed native evaluation code and exact transverse checkpoints at10k/20k/30k of v6.4 J8 and v6.7, using each version’s own loader and model digest assertions. Checkpoints for the requested v5_refine/v6.2/v6.3 runs are unavailable; the user confirmed they may have deleted them. Searches covered the project, /home/robot, /mnt/recover and /media/robot/data_00. v5_refine andv6.3 source remain; v6.2 source is absent. Therefore no exact old-model particle-set difference or controlled causal ablation against those deleted runs can be reported.
Quoted historical v5_refine/v6.2/v6.3 scores in the task are user-provided references, not newly verified checkpoint measurements. The installed v5_refine source contains2400 geometry nodes, EMA.002, normalized depth retained in metric mode, raw/tail ramp6k..10k and flatness outside the requested post10k-only regime. Thus the assertion that only four differences remain is not established by the installed source; it may refer to a different historical run. File hashes are preserved in audit_summary.json.

## Exact metric and sample attribution

`baseline/evaluation.py`: CH_pred_to_GT=mean(NN_distance²); HD95_pred_to_GT=quantile(NN_distance,.95). CH sums both directional squared means. HD95 takes the larger directional quantile per TEST frame, then averages frames. GT is TEST-index-aligned `ply/pc_{index+1:04d}.ply`. Units are native coordinates, not verified mm.
Pred is NOT expected-depth backprojection. It samples all positive-opacity Gaussian ellipsoids at the fully deformed center. Per-particle sample count is normalized-opacity1..10; Gaussian noise has CUDA seed1729+TEST index; dynamic scales are capped at.05*spatial_lr_scale, rotations normalized by build_rotation. Even off-camera and occluded Gaussians contribute. No visibility or boundary mask filters the metric.
The forensic script duplicates those samples exactly. Every audited frame has a compressed NPZ with particle ID, noise slot0..9 and NN distance for every sample with distance>.5; center outlier IDs and all-particle canonical/macro/final distances are also saved. `particles.npz` records original K4, dominant node ID, count/boundary partitions and aggregated outlier counts. These IDs are diagnostic only and never enter training.

## Stage probes: same nine TEST times in each checkpoint

Frames:0,25,50,75,100,124,149,174,199. All particles and all native samples are evaluated at each selected frame. These rows are nine-frame probes, not substitutes for the published full200-frame metrics. No snapshots before10k exist in the parent runs; exact onset within1..10000 cannot be identified.

| Version | Fine | Sample CH pred→GT | Sample HD95 pred→GT | Samples >.5 | Canonical center CH | Macro center CH | Full center CH |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6.4 | 10000 | 0.382342 | 1.454747 | 25.23% | 0.140068 | 0.507486 | 0.507486 |
| v6.4 | 20000 | 0.426359 | 1.651067 | 22.82% | 0.140317 | 0.569485 | 0.569484 |
| v6.4 | 30000 | 0.328654 | 1.471099 | 20.00% | 0.140320 | 0.469141 | 0.469134 |
| v6.7 | 10000 | 1.743921 | 3.334822 | 35.66% | 0.139763 | 2.753751 | 2.753751 |
| v6.7 | 20000 | 0.963180 | 2.483952 | 29.49% | 0.139806 | 1.475069 | 1.475065 |
| v6.7 | 30000 | 0.818843 | 2.305165 | 27.29% | 0.139801 | 1.360149 | 1.360141 |

Canonical centers are near GT at the initial time (frame0 center CH approximately.00075), but static canonical geometry alone has meanCH approximately.140 across the nine moving times. This is why clamping all motion to zero is not an appropriate fix. Within each run, canonical drift after10k is:

```json
{
  "v6.4": {
    "mean": 0.0028786102775484324,
    "p95": 0.01131430836394429,
    "max": 0.06839240342378616
  },
  "v6.7": {
    "mean": 0.0016540532233193517,
    "p95": 0.006777029903605576,
    "max": 0.054701320827007294
  }
}
```

## Which particles and which component

| Version at30k | Boundary share of outlier samples | Truly blind share | low15/count<3 locked share | Repaired K4 share |
|---|---:|---:|---:|---:|
| v6.4 | 40.87% | 71.32% | 23.50% | 0.0096% |
| v6.7 | 39.43% | 43.56% | 9.55% | 0.0000% |

These groups overlap and must not be summed. Approximately60% of outlier samples lie outside boundary_mask. v6.4 repaired only13 of200,000 K4 rows; those rows directly own about.01% of the30k outlier samples in the probe. Repair is restored as requested, but its missing direct rows do not establish the cause of the entire v6.7 regression. Indirect optimization effects and the node gate require controlled ablation to separate.
Macro (NodeMLP + native G3 translation decoder + J8) accounts for almost all excess center error; Macro-only and fully deformed centerCH differ by less than1e-5 in these probes. Micro/Harmonic are too small to explain multi-unit HD95. Ellipsoid noise spread p95 is about.087 native units atframe0, while center HD95 is1.75 forv6.4 and2.41 forv6.7 there. Therefore scale-sampling tails are not the dominant observed source.
The problem is already substantial by10k. v6.7 probe CH_pred_to_GT decreases from1.744 at10k to.819 at30k; it does not first arise after10k. Consequently a late-only boundary lock is insufficient. Node IDs are saved with per-particle outlier counts; top30 affected dominant nodes are listed in each summary.json. Broad interior involvement rules out assigning the entire failure to one boundary partition.

## Structural diagnosis and the additional fix

SC16 E_node penalizes neighbor displacement differences. Any coherent translation of a connected component has zero energy, irrespective of its magnitude. E_canon is also translation-invariant and its anchor follows XYZ. Sparse visible RGB/depth gradients do not constrain all extrapolated Macro positions. This mathematical nullspace is directly covered by a gradient regression test; the checkpoint evidence localizes the observed excess error to Macro, but does not prove that RGB MSE or sampler alone caused it.
v6.8 uses the requested native G3 repair/J8, removes the10-channel gate, and strictly disables raw/tail/flatness through10k. A single gamma-controlled regularizer fromFine1 is:

```text
L_geometry = .01 * ((1 + 9*gamma_auto)*(E_node + E_canon) + E_micro)
             + .001 * gamma_auto * mean(||Macro + Harmonic||²)
```
The10x maximum edge weight addresses weak spatial coupling; the weak absolute displacement prior removes the coherent-translation nullspace. It covers every particle, including outliers outside boundary_mask. The coefficients9 and.001 are explicit experimental choices, not recovered values from deleted checkpoints or guarantees. All motion remains learnable; no inference clipping, hard point deletion, GT correspondence, TEST mask or per-dataset switch is added. The gamma≈0 scene is nearly unaffected by these added terms. Preservation of PSNR/Fold still requires measurement.
Raw/tail/flatness use R=.5*(1-cos(pi*clamp((k-10000)/1500,0,1))). Their weights are0 through10000, then gamma*R*(.30,.04,.0005), held through30000. No opacity timing change, EMA overwrite, late release, RGB/sampler change or coarse moment reset is introduced. Native M2, appearance and U8 mechanisms remain otherwise as in the parent.

## Full200-frame final-checkpoint attribution

### v6.7 inference-only Macro decomposition (nine times)

| Variant | Center CH pred→GT | Center HD95 pred→GT | Mean center outliers |
|---|---:|---:|---:|
| raw_NodeMLP_J8 | 1.388261 | 2.817479 | 79035.7 |
| gated_NodeMLP_J8 | 1.368195 | 2.800526 | 78786.1 |
| no_gate_native_decoder_J8 | 1.363375 | 2.789813 | 78396.7 |
| native_gate_decoder_J8 | 1.360149 | 2.790405 | 78584.6 |
| native_gate_decoder_K4 | 1.364969 | 2.792282 | 78792.9 |

The large error already exists in raw NodeMLP displacement blended by J8. Bypassing the10-channel gate, the translation decoder or J8 at inference does not eliminate it. This localizes the learned field failure upstream of those inference operations; it does not measure how retraining without them would change optimization. The added regularizer therefore acts on the effective Macro field throughout training. No checkpoint tensor was changed by this ablation.

| Version | Frames | CH pred→GT | HD95 pred→GT | Fraction samples >.5 |
|---|---:|---:|---:|---:|
| v6.4 | 200 | 0.324437 | 1.460937 | 19.83% |
| v6.7 | 200 | 0.815641 | 2.299794 | 27.24% |

Both full forensic scans completed before launch and reproduced all four directional metrics from the original full evaluation to within1e-5. Every sample with distance>.5 is attributed to a particle and noise slot for all200 TEST frames. Native loader model digests are unchanged by each scan.

## Artifacts and reproducibility

- Diagnostic root: `/home/robot/thanhnc/colongraph/experiments/sc16_v6_8_audit`.
- `audit_summary.json`: probe table, canonical drift, full-scan summaries and source SHA256 hashes.
- `v6_{4,7}_{10000,20000,30000}_probe/`: nine-time stage evidence.
- `v6_{4,7}_30000_full/`: final full-TEST exact outlier attribution.
- Script: `scripts/forensic_v6_8.py`; documentation generator: `scripts/summarize_forensic_v6_8.py`.
- The training file-access guard rejects external checkpoints and GT PLY. New checkpoints include2k/5k as well as10k/20k/30k and a postcoarse canonical snapshot to remove the early-stage evidence gap.

Final score claims belong to the fresh run’s `REPORT_SC16_V6_8.md`; successful implementation and smoke tests alone are not evidence of reaching those scores.


## v6.8 forensic result (9 TEST frames; full metrics above)

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-8",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_8/run_01/transverse",
  "checkpoint_iteration": 30000,
  "read_only": true,
  "model_sha256": "1735834e48b56a07d5a368c86501eb344e3bdb4481c031f6539147863e316c9c",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.03195734020504848,
    "sample_HD95_pred_to_GT": 0.36920421890975447,
    "CH_GT_to_pred": 0.06563917412026259,
    "HD95_GT_to_pred": 0.6594522196659034,
    "sample_outlier_fraction": 0.01969655858305403
  },
  "top_nodes": [
    {
      "node": 1508,
      "outlier_samples": 4389,
      "particles": 241
    },
    {
      "node": 1857,
      "outlier_samples": 3843,
      "particles": 238
    },
    {
      "node": 1523,
      "outlier_samples": 3469,
      "particles": 309
    },
    {
      "node": 1659,
      "outlier_samples": 3450,
      "particles": 206
    },
    {
      "node": 176,
      "outlier_samples": 3238,
      "particles": 259
    },
    {
      "node": 1362,
      "outlier_samples": 3144,
      "particles": 339
    },
    {
      "node": 465,
      "outlier_samples": 3139,
      "particles": 238
    },
    {
      "node": 409,
      "outlier_samples": 3059,
      "particles": 309
    },
    {
      "node": 293,
      "outlier_samples": 3052,
      "particles": 238
    },
    {
      "node": 1241,
      "outlier_samples": 3032,
      "particles": 294
    },
    {
      "node": 94,
      "outlier_samples": 3010,
      "particles": 303
    },
    {
      "node": 578,
      "outlier_samples": 2994,
      "particles": 268
    },
    {
      "node": 710,
      "outlier_samples": 2813,
      "particles": 239
    },
    {
      "node": 1334,
      "outlier_samples": 2784,
      "particles": 314
    },
    {
      "node": 1331,
      "outlier_samples": 2736,
      "particles": 279
    },
    {
      "node": 673,
      "outlier_samples": 2704,
      "particles": 255
    },
    {
      "node": 1474,
      "outlier_samples": 2685,
      "particles": 231
    },
    {
      "node": 44,
      "outlier_samples": 2583,
      "particles": 454
    },
    {
      "node": 769,
      "outlier_samples": 2501,
      "particles": 237
    },
    {
      "node": 317,
      "outlier_samples": 2424,
      "particles": 187
    },
    {
      "node": 1147,
      "outlier_samples": 2351,
      "particles": 365
    },
    {
      "node": 1003,
      "outlier_samples": 2333,
      "particles": 221
    },
    {
      "node": 1201,
      "outlier_samples": 2326,
      "particles": 247
    },
    {
      "node": 1252,
      "outlier_samples": 2188,
      "particles": 246
    },
    {
      "node": 731,
      "outlier_samples": 2187,
      "particles": 380
    },
    {
      "node": 301,
      "outlier_samples": 2141,
      "particles": 344
    },
    {
      "node": 555,
      "outlier_samples": 2120,
      "particles": 251
    },
    {
      "node": 1291,
      "outlier_samples": 2054,
      "particles": 324
    },
    {
      "node": 1620,
      "outlier_samples": 1888,
      "particles": 235
    },
    {
      "node": 807,
      "outlier_samples": 1852,
      "particles": 82
    }
  ]
}

```
