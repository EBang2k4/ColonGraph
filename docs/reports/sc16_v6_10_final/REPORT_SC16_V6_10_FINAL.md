# SC16_v6_10_final — fresh seed 0

100 coarse + 30,000 fine Adam updates. TRAIN only optimization; full TEST evaluation. One gamma-controlled protocol.

## Full metrics

| Metric | transverse | sigmoid2 |
|---|---:|---:|
| TRAIN_PSNR | 42.76274631500244 | 29.661033531976123 |
| TEST_PSNR | 33.90615967750549 | 29.224629243214924 |
| TRAIN_TEST_PSNR_gap | 8.856586637496946 | 0.4364042887611994 |
| Fold_RGB_PSNR | 28.365967407226563 | 30.58287779490153 |
| SSIM | 0.9510167279839515 | 0.7546234958701663 |
| LPIPS_A | 0.2379537083208561 | 0.3646957418984837 |
| LPIPS_V | 0.3576836024224758 | 0.4003358723388778 |
| Depth_MSE_raw | 0.02825500172097236 | N/A |
| Depth_MSE_normalized | 0.0003476206492996425 | 0.009090497455973592 |
| Fold_Depth_RMSE | 0.3654015751183033 | N/A |
| Fold_Depth_RMSE_normalized | 0.04074736748822033 | 0.15082213334325287 |
| Prior_Depth_MSE_raw | N/A | 17642.87429470486 |
| Prior_Fold_Depth_RMSE | N/A | 227.33698823716907 |
| CH | 0.32271922734909536 | N/A |
| CH_pred_to_GT | 0.2762315738350927 | N/A |
| CH_GT_to_pred | 0.04648765351400263 | N/A |
| HD95 | 1.4478175220031073 | N/A |
| HD95_pred_to_GT | 1.4478175220031073 | N/A |
| HD95_GT_to_pred | 0.5482443349603419 | N/A |
| FPS | 47.246102480438864 | 65.07334027451583 |
| CUDA_FPS | 47.30452897524769 | 65.20166386607073 |
| peak_VRAM_MiB | 1476.1591796875 | 1842.1416015625 |
| training_wall_seconds | 3457.1143403850147 | 4582.548599577014 |
| gamma_auto | 0.999519552953497 | 2.927919352910327e-12 |
| boundary_count | 57670 | 108162 |
| blind_locked_count | 31881 | 55367 |
| truly_blind_count | 31881 | 55367 |
| admitted_count | 25789 | 52795 |
| truly_blind_all_particles | 100028 | 73486 |

## transverse — v6_10_targets_and_historical_sigmoid

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 33.906160 | >= 34.55 | False |
| Fold_RGB_PSNR | 28.365967 | >= 29.5 | False |
| CH_pred_to_GT | 0.276232 | <= 0.025 | False |
| CH_GT_to_pred | 0.046488 | <= 0.04 | False |
| HD95_pred_to_GT | 1.447818 | <= 0.25 | False |

## transverse — historical_secondary

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| Depth_MSE_raw | 0.028255 | <= 0.025 | False |
| Depth_MSE_normalized | 0.000348 | <= 0.00031 | False |

## sigmoid2 — v6_10_targets_and_historical_sigmoid

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 29.224629 | >= 29.22 | True |
| Fold_RGB_PSNR | 30.582878 | >= 30.55 | True |

## sigmoid2 — historical_secondary

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| Fold_RGB_PSNR | 30.582878 | >= 30.57 | True |
| LPIPS_A | 0.364696 | <= 0.348 | False |

## Compared with measured prior runs

| Scene | Baseline | Metric | Before | v6.10 | Delta |
|---|---|---|---:|---:|---:|
| transverse | v6.4 J8 | TEST_PSNR | 34.639143 | 33.906160 | -0.732984 |
| transverse | v6.4 J8 | Fold_RGB_PSNR | 29.626701 | 28.365967 | -1.260734 |
| transverse | v6.4 J8 | LPIPS_A | 0.247252 | 0.237954 | -0.009298 |
| transverse | v6.4 J8 | Depth_MSE_raw | 0.026432 | 0.028255 | +0.001823 |
| transverse | v6.4 J8 | Depth_MSE_normalized | 0.000616 | 0.000348 | -0.000269 |
| transverse | v6.4 J8 | CH | 0.373947 | 0.322719 | -0.051228 |
| transverse | v6.4 J8 | CH_pred_to_GT | 0.324437 | 0.276232 | -0.048205 |
| transverse | v6.4 J8 | CH_GT_to_pred | 0.049511 | 0.046488 | -0.003023 |
| transverse | v6.4 J8 | HD95 | 1.460937 | 1.447818 | -0.013120 |
| transverse | v6.4 J8 | HD95_pred_to_GT | 1.460937 | 1.447818 | -0.013120 |
| transverse | v6.4 J8 | HD95_GT_to_pred | 0.539095 | 0.548244 | +0.009149 |
| transverse | v6.6 | TEST_PSNR | 33.642429 | 33.906160 | +0.263731 |
| transverse | v6.6 | Fold_RGB_PSNR | 28.121242 | 28.365967 | +0.244726 |
| transverse | v6.6 | LPIPS_A | 0.275996 | 0.237954 | -0.038042 |
| transverse | v6.6 | Depth_MSE_raw | 0.060726 | 0.028255 | -0.032471 |
| transverse | v6.6 | Depth_MSE_normalized | 0.000794 | 0.000348 | -0.000447 |
| transverse | v6.6 | CH | 0.809442 | 0.322719 | -0.486722 |
| transverse | v6.6 | CH_pred_to_GT | 0.769790 | 0.276232 | -0.493558 |
| transverse | v6.6 | CH_GT_to_pred | 0.039652 | 0.046488 | +0.006836 |
| transverse | v6.6 | HD95 | 2.051240 | 1.447818 | -0.603422 |
| transverse | v6.6 | HD95_pred_to_GT | 2.051240 | 1.447818 | -0.603422 |
| transverse | v6.6 | HD95_GT_to_pred | 0.496729 | 0.548244 | +0.051516 |
| transverse | v6.7 | TEST_PSNR | 34.593518 | 33.906160 | -0.687359 |
| transverse | v6.7 | Fold_RGB_PSNR | 29.709284 | 28.365967 | -1.343317 |
| transverse | v6.7 | LPIPS_A | 0.238420 | 0.237954 | -0.000466 |
| transverse | v6.7 | Depth_MSE_raw | 0.027698 | 0.028255 | +0.000557 |
| transverse | v6.7 | Depth_MSE_normalized | 0.000348 | 0.000348 | -0.000000 |
| transverse | v6.7 | CH | 0.851887 | 0.322719 | -0.529168 |
| transverse | v6.7 | CH_pred_to_GT | 0.815641 | 0.276232 | -0.539410 |
| transverse | v6.7 | CH_GT_to_pred | 0.036246 | 0.046488 | +0.010242 |
| transverse | v6.7 | HD95 | 2.299794 | 1.447818 | -0.851977 |
| transverse | v6.7 | HD95_pred_to_GT | 2.299794 | 1.447818 | -0.851977 |
| transverse | v6.7 | HD95_GT_to_pred | 0.474178 | 0.548244 | +0.074066 |
| transverse | v6.8 | TEST_PSNR | 31.796907 | 33.906160 | +2.109253 |
| transverse | v6.8 | Fold_RGB_PSNR | 27.404999 | 28.365967 | +0.960968 |
| transverse | v6.8 | LPIPS_A | 0.229085 | 0.237954 | +0.008869 |
| transverse | v6.8 | Depth_MSE_raw | 0.037122 | 0.028255 | -0.008867 |
| transverse | v6.8 | Depth_MSE_normalized | 0.000476 | 0.000348 | -0.000128 |
| transverse | v6.8 | CH | 0.097868 | 0.322719 | +0.224852 |
| transverse | v6.8 | CH_pred_to_GT | 0.031518 | 0.276232 | +0.244713 |
| transverse | v6.8 | CH_GT_to_pred | 0.066349 | 0.046488 | -0.019862 |
| transverse | v6.8 | HD95 | 0.661733 | 1.447818 | +0.786085 |
| transverse | v6.8 | HD95_pred_to_GT | 0.369010 | 1.447818 | +1.078808 |
| transverse | v6.8 | HD95_GT_to_pred | 0.661733 | 0.548244 | -0.113489 |
| transverse | v6.9 | TEST_PSNR | 32.998482 | 33.906160 | +0.907678 |
| transverse | v6.9 | Fold_RGB_PSNR | 28.159539 | 28.365967 | +0.206428 |
| transverse | v6.9 | LPIPS_A | 0.233807 | 0.237954 | +0.004147 |
| transverse | v6.9 | Depth_MSE_raw | 0.026005 | 0.028255 | +0.002250 |
| transverse | v6.9 | Depth_MSE_normalized | 0.000319 | 0.000348 | +0.000028 |
| transverse | v6.9 | CH | 0.118588 | 0.322719 | +0.204131 |
| transverse | v6.9 | CH_pred_to_GT | 0.059289 | 0.276232 | +0.216942 |
| transverse | v6.9 | CH_GT_to_pred | 0.059299 | 0.046488 | -0.012811 |
| transverse | v6.9 | HD95 | 0.682305 | 1.447818 | +0.765513 |
| transverse | v6.9 | HD95_pred_to_GT | 0.503562 | 1.447818 | +0.944256 |
| transverse | v6.9 | HD95_GT_to_pred | 0.627080 | 0.548244 | -0.078836 |
| sigmoid2 | v6.4 J8 | TEST_PSNR | 29.196771 | 29.224629 | +0.027858 |
| sigmoid2 | v6.4 J8 | Fold_RGB_PSNR | 30.535785 | 30.582878 | +0.047093 |
| sigmoid2 | v6.4 J8 | LPIPS_A | 0.367822 | 0.364696 | -0.003126 |
| sigmoid2 | v6.4 J8 | Depth_MSE_normalized | 0.008766 | 0.009090 | +0.000325 |
| sigmoid2 | v6.6 | TEST_PSNR | 29.285537 | 29.224629 | -0.060908 |
| sigmoid2 | v6.6 | Fold_RGB_PSNR | 30.494531 | 30.582878 | +0.088347 |
| sigmoid2 | v6.6 | LPIPS_A | 0.364409 | 0.364696 | +0.000287 |
| sigmoid2 | v6.6 | Depth_MSE_normalized | 0.010206 | 0.009090 | -0.001116 |
| sigmoid2 | v6.7 | TEST_PSNR | 29.266947 | 29.224629 | -0.042317 |
| sigmoid2 | v6.7 | Fold_RGB_PSNR | 30.558731 | 30.582878 | +0.024147 |
| sigmoid2 | v6.7 | LPIPS_A | 0.366862 | 0.364696 | -0.002167 |
| sigmoid2 | v6.7 | Depth_MSE_normalized | 0.008839 | 0.009090 | +0.000251 |
| sigmoid2 | v6.8 | TEST_PSNR | 29.166714 | 29.224629 | +0.057916 |
| sigmoid2 | v6.8 | Fold_RGB_PSNR | 30.503123 | 30.582878 | +0.079754 |
| sigmoid2 | v6.8 | LPIPS_A | 0.369638 | 0.364696 | -0.004943 |
| sigmoid2 | v6.8 | Depth_MSE_normalized | 0.009501 | 0.009090 | -0.000411 |
| sigmoid2 | v6.9 | TEST_PSNR | 29.126938 | 29.224629 | +0.097691 |
| sigmoid2 | v6.9 | Fold_RGB_PSNR | 30.383658 | 30.582878 | +0.199220 |
| sigmoid2 | v6.9 | LPIPS_A | 0.375837 | 0.364696 | -0.011141 |
| sigmoid2 | v6.9 | Depth_MSE_normalized | 0.010513 | 0.009090 | -0.001423 |

## Protocol and interpretation

2000 deterministic FPS geometry and2000 appearance nodes; native v6.7 G3 without K4 repair,10-channel gate at5k, native J8. Standard M2 only; no v6.8/v6.9 extra guard or zero-directed scaling.
Node10-channel propagation follows the retained G3 decoder before J8. Sources detached, confidence-weighted TRAIN G3 edges;3..6 rounds determined by graph hop coverage. Particle SC16 propagation uses6 rounds on effective Macro+Harmonic+Micro; sources detached.
Confidence: count/10 clamped to1. Node count uses deformed node-center TRAIN frusta; particle count is max(native radii, center-frustum). All views scanned after coarse100 and raw underlying model at fine10000. Before2k, node graph is spatial6-NN; after2k, fixed native G3.
J8 residual logits multiplied by effective particle confidence. Canonical offset from saved true xyz100 propagated only for native_count==0; applied in forward without parameter/Adam mutation. Gamma below1e-6 is exact identity. Standard M2 canonical EMA remains on raw canonical parameters.
Detach prevents source-path gradients in the new operator; it does not remove coupling through shared NodeMLP parameters, the existing G3 decoder or standard M2. Unobserved components beyond6 hops do not have guaranteed observed motion information.
Raw/tail/flatness zero through10k, cosine ramp to .30/.04/.0005*gamma by11500 then hold. v6.7 RGB/sampler/top32/Micro boundary, canonical Adam moments and EMA.005 retained.
CH is the sum of directional mean squared NN distances; HD95 is max directional95th percentile per frame, averaged across TEST. All native positive-opacity Gaussian samples included. C3VD depth is a monocular prior, physical millimetres unverified. FPS is render-only; VRAM is training PyTorch peak allocated.
truly_blind_count is the historical boundary-only count; truly_blind_all_particles counts all TRAIN-unseen particles. Neither uses TEST visibility.

## Stage probes (diagnostic subsets; final table above uses all TEST frames)

| Scene | Fine step | TEST frames | PSNR | Fold PSNR | Depth MSE raw | CH | HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| transverse | 10000 | 9 | 25.702656004163956 | 22.706049389309353 | 0.773999035358429 | 0.8007170542777095 | 2.004897773092599 |
| transverse | 11000 | 9 | 28.272512647840713 | 23.37528567843967 | 0.15094507071706983 | 0.4509699900118981 | 1.654123680215737 |
| transverse | 20000 | 9 | 32.357398139105904 | 26.26740900675456 | 0.03253656584355566 | 0.35402498353193246 | 1.5385946555395342 |
| sigmoid2 | 10000 | 9 | 28.661357243855793 | 30.50808228386773 | None | None | None |
| sigmoid2 | 11000 | 9 | 28.165246539645725 | 29.82411872016059 | None | None | None |
| sigmoid2 | 20000 | 9 | 30.010024812486435 | 31.677173402574326 | None | None | None |

RGB/depth stage probes use the first9 TEST cameras (partial); geometric forensic probes separately span9 evenly spaced TEST timestamps. These are not substitutes for full TEST metrics.

## Forensic stage probes (transverse,9 evenly spaced TEST timestamps)

### Fine 10000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-10-final",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_10_final/run_01/transverse",
  "checkpoint_iteration": 10000,
  "read_only": true,
  "model_sha256": "b9f1879c4e54873ffc5fd38a5f0badf0f4e99658de6b349a6cf3d61208b30a5b",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.563828779265196,
    "sample_HD95_pred_to_GT": 1.826117333625536,
    "CH_GT_to_pred": 0.1302763485862211,
    "HD95_GT_to_pred": 0.7634599943624509,
    "sample_outlier_fraction": 0.3037083698971385
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 9234,
      "particles": 342
    },
    {
      "node": 805,
      "outlier_samples": 8451,
      "particles": 281
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285
    },
    {
      "node": 1518,
      "outlier_samples": 6813,
      "particles": 286
    },
    {
      "node": 1235,
      "outlier_samples": 6804,
      "particles": 378
    },
    {
      "node": 325,
      "outlier_samples": 6723,
      "particles": 249
    },
    {
      "node": 788,
      "outlier_samples": 6588,
      "particles": 244
    },
    {
      "node": 769,
      "outlier_samples": 6399,
      "particles": 237
    },
    {
      "node": 1326,
      "outlier_samples": 6372,
      "particles": 236
    },
    {
      "node": 950,
      "outlier_samples": 6318,
      "particles": 234
    },
    {
      "node": 1094,
      "outlier_samples": 6129,
      "particles": 227
    },
    {
      "node": 607,
      "outlier_samples": 6048,
      "particles": 224
    },
    {
      "node": 1374,
      "outlier_samples": 6039,
      "particles": 300
    },
    {
      "node": 1058,
      "outlier_samples": 6021,
      "particles": 223
    },
    {
      "node": 595,
      "outlier_samples": 6003,
      "particles": 331
    },
    {
      "node": 1003,
      "outlier_samples": 5967,
      "particles": 221
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220
    },
    {
      "node": 815,
      "outlier_samples": 5913,
      "particles": 219
    },
    {
      "node": 286,
      "outlier_samples": 5886,
      "particles": 246
    },
    {
      "node": 618,
      "outlier_samples": 5859,
      "particles": 217
    },
    {
      "node": 413,
      "outlier_samples": 5850,
      "particles": 267
    },
    {
      "node": 1426,
      "outlier_samples": 5850,
      "particles": 325
    },
    {
      "node": 590,
      "outlier_samples": 5832,
      "particles": 171
    },
    {
      "node": 187,
      "outlier_samples": 5796,
      "particles": 240
    },
    {
      "node": 153,
      "outlier_samples": 5697,
      "particles": 211
    },
    {
      "node": 1456,
      "outlier_samples": 5670,
      "particles": 210
    },
    {
      "node": 793,
      "outlier_samples": 5670,
      "particles": 210
    },
    {
      "node": 751,
      "outlier_samples": 5616,
      "particles": 208
    },
    {
      "node": 117,
      "outlier_samples": 5616,
      "particles": 208
    },
    {
      "node": 833,
      "outlier_samples": 5526,
      "particles": 236
    }
  ]
}

```
### Fine 11000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-10-final",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_10_final/run_01/transverse",
  "checkpoint_iteration": 11000,
  "read_only": true,
  "model_sha256": "56acb008912b487b2f7c0cbff8196bcfdfaf1ca725ba61ba455940fc1322dd0f",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.3725348915616186,
    "sample_HD95_pred_to_GT": 1.582495348941333,
    "CH_GT_to_pred": 0.05904513556809959,
    "HD95_GT_to_pred": 0.5949954870662487,
    "sample_outlier_fraction": 0.2141261202718436
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 9234,
      "particles": 342
    },
    {
      "node": 805,
      "outlier_samples": 8514,
      "particles": 281
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285
    },
    {
      "node": 1518,
      "outlier_samples": 7200,
      "particles": 286
    },
    {
      "node": 1235,
      "outlier_samples": 6804,
      "particles": 378
    },
    {
      "node": 325,
      "outlier_samples": 6723,
      "particles": 249
    },
    {
      "node": 413,
      "outlier_samples": 6705,
      "particles": 267
    },
    {
      "node": 788,
      "outlier_samples": 6588,
      "particles": 244
    },
    {
      "node": 765,
      "outlier_samples": 6489,
      "particles": 439
    },
    {
      "node": 769,
      "outlier_samples": 6399,
      "particles": 237
    },
    {
      "node": 1326,
      "outlier_samples": 6372,
      "particles": 236
    },
    {
      "node": 187,
      "outlier_samples": 6345,
      "particles": 240
    },
    {
      "node": 950,
      "outlier_samples": 6318,
      "particles": 234
    },
    {
      "node": 1094,
      "outlier_samples": 6129,
      "particles": 227
    },
    {
      "node": 1003,
      "outlier_samples": 6129,
      "particles": 221
    },
    {
      "node": 833,
      "outlier_samples": 6127,
      "particles": 236
    },
    {
      "node": 590,
      "outlier_samples": 6102,
      "particles": 171
    },
    {
      "node": 1374,
      "outlier_samples": 6097,
      "particles": 300
    },
    {
      "node": 607,
      "outlier_samples": 6048,
      "particles": 224
    },
    {
      "node": 1058,
      "outlier_samples": 6021,
      "particles": 223
    },
    {
      "node": 1237,
      "outlier_samples": 6012,
      "particles": 476
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220
    },
    {
      "node": 815,
      "outlier_samples": 5913,
      "particles": 219
    },
    {
      "node": 286,
      "outlier_samples": 5900,
      "particles": 246
    },
    {
      "node": 618,
      "outlier_samples": 5859,
      "particles": 217
    },
    {
      "node": 1426,
      "outlier_samples": 5850,
      "particles": 325
    },
    {
      "node": 153,
      "outlier_samples": 5697,
      "particles": 211
    },
    {
      "node": 595,
      "outlier_samples": 5680,
      "particles": 331
    },
    {
      "node": 793,
      "outlier_samples": 5670,
      "particles": 210
    },
    {
      "node": 1456,
      "outlier_samples": 5670,
      "particles": 210
    }
  ]
}

```
### Fine 20000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-10-final",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_10_final/run_01/transverse",
  "checkpoint_iteration": 20000,
  "read_only": true,
  "model_sha256": "374908f5e3e75e9b281b49a7db3605238eddcf6c0a0c7476379b3e2803128dab",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.3071241806630624,
    "sample_HD95_pred_to_GT": 1.5097316945910424,
    "CH_GT_to_pred": 0.04468220774918386,
    "HD95_GT_to_pred": 0.5370623814246528,
    "sample_outlier_fraction": 0.16743836814606283
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 9234,
      "particles": 342
    },
    {
      "node": 805,
      "outlier_samples": 8514,
      "particles": 281
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285
    },
    {
      "node": 1518,
      "outlier_samples": 7205,
      "particles": 286
    },
    {
      "node": 1235,
      "outlier_samples": 6804,
      "particles": 378
    },
    {
      "node": 325,
      "outlier_samples": 6723,
      "particles": 249
    },
    {
      "node": 413,
      "outlier_samples": 6705,
      "particles": 267
    },
    {
      "node": 788,
      "outlier_samples": 6588,
      "particles": 244
    },
    {
      "node": 1374,
      "outlier_samples": 6400,
      "particles": 300
    },
    {
      "node": 769,
      "outlier_samples": 6399,
      "particles": 237
    },
    {
      "node": 1326,
      "outlier_samples": 6372,
      "particles": 236
    },
    {
      "node": 187,
      "outlier_samples": 6354,
      "particles": 240
    },
    {
      "node": 950,
      "outlier_samples": 6318,
      "particles": 234
    },
    {
      "node": 1003,
      "outlier_samples": 6174,
      "particles": 221
    },
    {
      "node": 833,
      "outlier_samples": 6136,
      "particles": 236
    },
    {
      "node": 1094,
      "outlier_samples": 6129,
      "particles": 227
    },
    {
      "node": 1237,
      "outlier_samples": 6118,
      "particles": 476
    },
    {
      "node": 590,
      "outlier_samples": 6102,
      "particles": 171
    },
    {
      "node": 607,
      "outlier_samples": 6048,
      "particles": 224
    },
    {
      "node": 1058,
      "outlier_samples": 6021,
      "particles": 223
    },
    {
      "node": 765,
      "outlier_samples": 5997,
      "particles": 439
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220
    },
    {
      "node": 286,
      "outlier_samples": 5923,
      "particles": 246
    },
    {
      "node": 815,
      "outlier_samples": 5913,
      "particles": 219
    },
    {
      "node": 618,
      "outlier_samples": 5859,
      "particles": 217
    },
    {
      "node": 1426,
      "outlier_samples": 5850,
      "particles": 325
    },
    {
      "node": 153,
      "outlier_samples": 5697,
      "particles": 211
    },
    {
      "node": 1456,
      "outlier_samples": 5670,
      "particles": 210
    },
    {
      "node": 793,
      "outlier_samples": 5670,
      "particles": 210
    },
    {
      "node": 1021,
      "outlier_samples": 5643,
      "particles": 209
    }
  ]
}

```
### Fine 30000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-10-final",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_10_final/run_01/transverse",
  "checkpoint_iteration": 30000,
  "read_only": true,
  "model_sha256": "1933868569271192ba082a10648fabafd14964dac380bfdb0e9a2db0a6e28fc9",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.2810259389052842,
    "sample_HD95_pred_to_GT": 1.4623746298065712,
    "CH_GT_to_pred": 0.04632049574341242,
    "HD95_GT_to_pred": 0.5482304532561421,
    "sample_outlier_fraction": 0.15372060049052438
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 9234,
      "particles": 342
    },
    {
      "node": 805,
      "outlier_samples": 8514,
      "particles": 281
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285
    },
    {
      "node": 1518,
      "outlier_samples": 7205,
      "particles": 286
    },
    {
      "node": 1235,
      "outlier_samples": 6804,
      "particles": 378
    },
    {
      "node": 325,
      "outlier_samples": 6723,
      "particles": 249
    },
    {
      "node": 413,
      "outlier_samples": 6705,
      "particles": 267
    },
    {
      "node": 788,
      "outlier_samples": 6588,
      "particles": 244
    },
    {
      "node": 1374,
      "outlier_samples": 6428,
      "particles": 300
    },
    {
      "node": 769,
      "outlier_samples": 6399,
      "particles": 237
    },
    {
      "node": 1326,
      "outlier_samples": 6372,
      "particles": 236
    },
    {
      "node": 187,
      "outlier_samples": 6354,
      "particles": 240
    },
    {
      "node": 950,
      "outlier_samples": 6318,
      "particles": 234
    },
    {
      "node": 1003,
      "outlier_samples": 6174,
      "particles": 221
    },
    {
      "node": 833,
      "outlier_samples": 6136,
      "particles": 236
    },
    {
      "node": 1094,
      "outlier_samples": 6129,
      "particles": 227
    },
    {
      "node": 1237,
      "outlier_samples": 6126,
      "particles": 476
    },
    {
      "node": 590,
      "outlier_samples": 6102,
      "particles": 171
    },
    {
      "node": 765,
      "outlier_samples": 6076,
      "particles": 439
    },
    {
      "node": 607,
      "outlier_samples": 6048,
      "particles": 224
    },
    {
      "node": 1058,
      "outlier_samples": 6021,
      "particles": 223
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220
    },
    {
      "node": 815,
      "outlier_samples": 5913,
      "particles": 219
    },
    {
      "node": 618,
      "outlier_samples": 5859,
      "particles": 217
    },
    {
      "node": 1426,
      "outlier_samples": 5850,
      "particles": 325
    },
    {
      "node": 286,
      "outlier_samples": 5837,
      "particles": 246
    },
    {
      "node": 153,
      "outlier_samples": 5697,
      "particles": 211
    },
    {
      "node": 793,
      "outlier_samples": 5670,
      "particles": 210
    },
    {
      "node": 1456,
      "outlier_samples": 5670,
      "particles": 210
    },
    {
      "node": 1021,
      "outlier_samples": 5643,
      "particles": 209
    }
  ]
}

```

## Implementation audit

# v6.10 implementation choices and limits

This is the exact v6.7 2000-FPS geometry/2000 appearance backbone, with the v6.8
clean pre10k/held post10k depth schedule and one-way detached-source co-motion.
G3 K4 repair stays OFF for both datasets to preserve the v6.7 topology. Read-only
checkpoint comparisons cannot establish the causal effect of enabling repair in
fresh training; no choice was optimized using TEST metrics.

The confidence protocol was fixed before measuring TEST: threshold10 TRAIN views,
linear count/10 with an exact upper plateau1. Node counts use direct deformed node
centers; particle confidence uses max(raster radii counts, center-frustum counts).
Gamma<1e-6 bypasses the operator exactly. Node edges use spatial6-NN before2k,
then native G3. Sources are reweighted by confidence+.001 and rows normalized.
Node rounds are determined by maximum reachable TRAIN graph distance, clamped
3..6; surface rounds are6. Unreachable/farther components are reported, not hidden.

Node propagation runs after the existing G3 decoder and10-channel gate, before
J8 blending. J8 residual logits receive particle confidence. SC16 propagates
Macro+Harmonic and Micro as concatenated fields, a linear equivalent of propagating
their sum; the resulting components feed unchanged standard M2. The canonical
term of M2 and its EMA remain on raw canonical parameters as before.

For true native-count0 particles, canonical offsets from the saved coarse100 XYZ
are propagated with detached SC16 sources and gamma blending. This is a forward
constraint, not an extra loss or an optimizer-state reset. Observed outputs are
kept exactly where possible; tiny summation roundoff is not a physical change.
Confidence is scanned after coarse100 and refreshed from the underlying model
with co-motion temporarily disabled at10k. Boundary Micro counts retain the native
boundary scan of the actual model; those counts and confidence counts are labelled
separately. No TEST-dependent threshold, graph or training mask is used.

## Mathematical and measurement limits

`radii>0` is computed before raster compositing. It reports near-plane/covariance/
footprint culling, not occlusion. The independent center-frustum test distinguishes
center projection from footprint overlap; neither proves a particle contributes
visible RGB through accumulated alpha. Zero native counts cannot be called an
occlusion measurement.

Detach blocks only the neighbor-source path of the new operator. Shared NodeMLP
parameters and retained G3/M2 still couple outputs, so a global zero-backward-drag
guarantee would be false. Uniform nonzero displacement is preserved by row-stochastic
propagation: no explicit magnitude prior or scaling toward the origin remains.

The saved v6.4/v6.7 releases lack full coarse100 XYZ. Their read-only experiment
therefore measures node+particle co-motion and J8 confidence, not canonical-offset
correction. Their moving EMA was not substituted for the missing canonical anchor.
Fresh v6.10 saves and cold-verifies the true anchor. Read-only TEST comparisons
measure a frozen operator; they do not guarantee fresh-training target attainment.

