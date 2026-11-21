# SC16_v6_9 — fresh seed 0

100 coarse + 30,000 fine Adam updates. TRAIN only optimization; full TEST evaluation. One gamma-controlled protocol.

## Full metrics

| Metric | transverse | sigmoid2 |
|---|---:|---:|
| TRAIN_PSNR | 42.95065319061279 | 29.535569471026225 |
| TEST_PSNR | 32.99848217010498 | 29.126938184102375 |
| TRAIN_TEST_PSNR_gap | 9.952171020507812 | 0.40863128692384976 |
| Fold_RGB_PSNR | 28.15953936576843 | 30.383657508426243 |
| SSIM | 0.9493745756149292 | 0.752454411652353 |
| LPIPS_A | 0.23380712300539017 | 0.3758366037574079 |
| LPIPS_V | 0.35496144950389863 | 0.40757297807269627 |
| Depth_MSE_raw | 0.026005107839591802 | N/A |
| Depth_MSE_normalized | 0.0003193863261549268 | 0.010513442083417127 |
| Fold_Depth_RMSE | 0.34590435057878494 | N/A |
| Fold_Depth_RMSE_normalized | 0.03863209842704236 | 0.17109282914963034 |
| Prior_Depth_MSE_raw | N/A | 16501.500013563367 |
| Prior_Fold_Depth_RMSE | N/A | 222.21170722113715 |
| CH | 0.11858833541955907 | N/A |
| CH_pred_to_GT | 0.05928920358110773 | N/A |
| CH_GT_to_pred | 0.05929913183845132 | N/A |
| HD95 | 0.6823048926243647 | N/A |
| HD95_pred_to_GT | 0.5035617767501128 | N/A |
| HD95_GT_to_pred | 0.6270803117016018 | N/A |
| FPS | 90.88671187646918 | 65.4872451310466 |
| CUDA_FPS | 91.09225575922484 | 65.5789040871809 |
| peak_VRAM_MiB | 1398.92333984375 | 1777.72900390625 |
| training_wall_seconds | 3385.8600533639838 | 4714.316756788001 |
| gamma_auto | 0.9995195972198616 | 2.927920287969353e-12 |
| boundary_count | 57679 | 108150 |
| blind_locked_count | 31873 | 55381 |
| truly_blind_count | 31873 | 55381 |
| admitted_count | 25806 | 52769 |
| truly_blind_all_particles | 90024 | 76120 |

## transverse — historical_v6_8_targets

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 32.998482 | >= 34.5 | False |
| Fold_RGB_PSNR | 28.159539 | >= 29.26 | False |
| CH | 0.118588 | <= 0.064 | False |
| CH_pred_to_GT | 0.059289 | <= 0.028 | False |
| CH_GT_to_pred | 0.059299 | <= 0.049 | False |
| HD95 | 0.682305 | <= 0.56 | False |
| HD95_pred_to_GT | 0.503562 | <= 0.3 | False |
| HD95_GT_to_pred | 0.627080 | <= 0.54 | False |

## transverse — historical_secondary

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| Depth_MSE_raw | 0.026005 | <= 0.025 | False |
| Depth_MSE_normalized | 0.000319 | <= 0.00031 | False |

## sigmoid2 — historical_v6_8_targets

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 29.126938 | >= 29.22 | False |
| Fold_RGB_PSNR | 30.383658 | >= 30.55 | False |

## sigmoid2 — historical_secondary

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| Fold_RGB_PSNR | 30.383658 | >= 30.57 | False |
| LPIPS_A | 0.375837 | <= 0.348 | False |

## Compared with measured prior runs

| Scene | Baseline | Metric | Before | v6.9 | Delta |
|---|---|---|---:|---:|---:|
| transverse | v6.4 J8 | TEST_PSNR | 34.639143 | 32.998482 | -1.640661 |
| transverse | v6.4 J8 | Fold_RGB_PSNR | 29.626701 | 28.159539 | -1.467162 |
| transverse | v6.4 J8 | LPIPS_A | 0.247252 | 0.233807 | -0.013444 |
| transverse | v6.4 J8 | Depth_MSE_raw | 0.026432 | 0.026005 | -0.000427 |
| transverse | v6.4 J8 | Depth_MSE_normalized | 0.000616 | 0.000319 | -0.000297 |
| transverse | v6.4 J8 | CH | 0.373947 | 0.118588 | -0.255359 |
| transverse | v6.4 J8 | CH_pred_to_GT | 0.324437 | 0.059289 | -0.265147 |
| transverse | v6.4 J8 | CH_GT_to_pred | 0.049511 | 0.059299 | +0.009788 |
| transverse | v6.4 J8 | HD95 | 1.460937 | 0.682305 | -0.778632 |
| transverse | v6.4 J8 | HD95_pred_to_GT | 1.460937 | 0.503562 | -0.957375 |
| transverse | v6.4 J8 | HD95_GT_to_pred | 0.539095 | 0.627080 | +0.087985 |
| transverse | v6.6 | TEST_PSNR | 33.642429 | 32.998482 | -0.643947 |
| transverse | v6.6 | Fold_RGB_PSNR | 28.121242 | 28.159539 | +0.038297 |
| transverse | v6.6 | LPIPS_A | 0.275996 | 0.233807 | -0.042189 |
| transverse | v6.6 | Depth_MSE_raw | 0.060726 | 0.026005 | -0.034721 |
| transverse | v6.6 | Depth_MSE_normalized | 0.000794 | 0.000319 | -0.000475 |
| transverse | v6.6 | CH | 0.809442 | 0.118588 | -0.690853 |
| transverse | v6.6 | CH_pred_to_GT | 0.769790 | 0.059289 | -0.710501 |
| transverse | v6.6 | CH_GT_to_pred | 0.039652 | 0.059299 | +0.019647 |
| transverse | v6.6 | HD95 | 2.051240 | 0.682305 | -1.368935 |
| transverse | v6.6 | HD95_pred_to_GT | 2.051240 | 0.503562 | -1.547678 |
| transverse | v6.6 | HD95_GT_to_pred | 0.496729 | 0.627080 | +0.130352 |
| transverse | v6.7 | TEST_PSNR | 34.593518 | 32.998482 | -1.595036 |
| transverse | v6.7 | Fold_RGB_PSNR | 29.709284 | 28.159539 | -1.549745 |
| transverse | v6.7 | LPIPS_A | 0.238420 | 0.233807 | -0.004613 |
| transverse | v6.7 | Depth_MSE_raw | 0.027698 | 0.026005 | -0.001693 |
| transverse | v6.7 | Depth_MSE_normalized | 0.000348 | 0.000319 | -0.000028 |
| transverse | v6.7 | CH | 0.851887 | 0.118588 | -0.733299 |
| transverse | v6.7 | CH_pred_to_GT | 0.815641 | 0.059289 | -0.756352 |
| transverse | v6.7 | CH_GT_to_pred | 0.036246 | 0.059299 | +0.023054 |
| transverse | v6.7 | HD95 | 2.299794 | 0.682305 | -1.617489 |
| transverse | v6.7 | HD95_pred_to_GT | 2.299794 | 0.503562 | -1.796232 |
| transverse | v6.7 | HD95_GT_to_pred | 0.474178 | 0.627080 | +0.152902 |
| transverse | v6.8 | TEST_PSNR | 31.796907 | 32.998482 | +1.201575 |
| transverse | v6.8 | Fold_RGB_PSNR | 27.404999 | 28.159539 | +0.754540 |
| transverse | v6.8 | LPIPS_A | 0.229085 | 0.233807 | +0.004722 |
| transverse | v6.8 | Depth_MSE_raw | 0.037122 | 0.026005 | -0.011117 |
| transverse | v6.8 | Depth_MSE_normalized | 0.000476 | 0.000319 | -0.000156 |
| transverse | v6.8 | CH | 0.097868 | 0.118588 | +0.020721 |
| transverse | v6.8 | CH_pred_to_GT | 0.031518 | 0.059289 | +0.027771 |
| transverse | v6.8 | CH_GT_to_pred | 0.066349 | 0.059299 | -0.007050 |
| transverse | v6.8 | HD95 | 0.661733 | 0.682305 | +0.020572 |
| transverse | v6.8 | HD95_pred_to_GT | 0.369010 | 0.503562 | +0.134552 |
| transverse | v6.8 | HD95_GT_to_pred | 0.661733 | 0.627080 | -0.034653 |
| sigmoid2 | v6.4 J8 | TEST_PSNR | 29.196771 | 29.126938 | -0.069833 |
| sigmoid2 | v6.4 J8 | Fold_RGB_PSNR | 30.535785 | 30.383658 | -0.152127 |
| sigmoid2 | v6.4 J8 | LPIPS_A | 0.367822 | 0.375837 | +0.008015 |
| sigmoid2 | v6.4 J8 | Depth_MSE_normalized | 0.008766 | 0.010513 | +0.001748 |
| sigmoid2 | v6.6 | TEST_PSNR | 29.285537 | 29.126938 | -0.158599 |
| sigmoid2 | v6.6 | Fold_RGB_PSNR | 30.494531 | 30.383658 | -0.110874 |
| sigmoid2 | v6.6 | LPIPS_A | 0.364409 | 0.375837 | +0.011428 |
| sigmoid2 | v6.6 | Depth_MSE_normalized | 0.010206 | 0.010513 | +0.000307 |
| sigmoid2 | v6.7 | TEST_PSNR | 29.266947 | 29.126938 | -0.140008 |
| sigmoid2 | v6.7 | Fold_RGB_PSNR | 30.558731 | 30.383658 | -0.175073 |
| sigmoid2 | v6.7 | LPIPS_A | 0.366862 | 0.375837 | +0.008974 |
| sigmoid2 | v6.7 | Depth_MSE_normalized | 0.008839 | 0.010513 | +0.001674 |
| sigmoid2 | v6.8 | TEST_PSNR | 29.166714 | 29.126938 | -0.039775 |
| sigmoid2 | v6.8 | Fold_RGB_PSNR | 30.503123 | 30.383658 | -0.119466 |
| sigmoid2 | v6.8 | LPIPS_A | 0.369638 | 0.375837 | +0.006198 |
| sigmoid2 | v6.8 | Depth_MSE_normalized | 0.009501 | 0.010513 | +0.001012 |

## Protocol and interpretation

2400 geometry nodes (2000 FPS +400 coarse-gradient importance), immutable2000 appearance nodes. Native G3 K4 repair at2k, zero-initialized10-channel gate before existing G3 decoder at5k, native J8 at5k. SC16 IDs/weights remain fixed.
Standard M2 = .01*(E_node+E_micro+E_canon) on rendered effective motion. Separate guard uses raw Macro edge differences weighted by max(u_i²,u_j²), coefficient .08*gamma, plus raw Macro+Harmonic magnitude weighted by u_i², coefficient .0015*gamma. u=exp(-TRAIN_count/3). Full TRAIN scans after coarse100 and at fine10000.
Translation Macro and Harmonic alone receive scale1-.85*gamma*R*u², cosine ramp10000..11000 then hold. No direct damping of rotation, scale, Micro or color. The exponential is not a hard cutoff; observed endpoints can receive coupling gradients from unobserved neighbors.
Raw/tail/flatness exactly zero through10000, cosine ramp to .30/.04/.0005 times gamma at11500 then hold. Native v6.7 RGB, sampler, top32 attenuation and Micro boundary factors retained. EMA .005 after Adam with no anchor overwrite.
CH is the sum of directional mean squared NN distances; HD95 is max directional95th percentile per frame, averaged across TEST. All native positive-opacity Gaussian samples included. C3VD depth is a monocular prior, physical millimetres unverified. FPS is render-only; VRAM is training PyTorch peak allocated.
truly_blind_count is the historical boundary-only count; truly_blind_all_particles counts all TRAIN-unseen particles. Neither uses TEST visibility.

## Stage probes (diagnostic subsets; final table above uses all TEST frames)

| Scene | Fine step | TEST frames | PSNR | Fold PSNR | Depth MSE raw | CH | HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| transverse | 10000 | 9 | 26.174148559570312 | 23.79327604505751 | 0.6800199879540337 | 0.581534242100635 | 1.5892900410159063 |
| transverse | 11000 | 9 | 25.607310612996418 | 25.878751542833115 | 0.16914600961738163 | 0.08708646530363445 | 0.6446674892658005 |
| transverse | 20000 | 9 | 24.328946007622612 | 25.026136186387802 | 0.06398141963614358 | 0.07271584988844414 | 0.6586707759552946 |
| sigmoid2 | 10000 | 9 | 28.4113712310791 | 29.848061243693035 | None | None | None |
| sigmoid2 | 11000 | 9 | 28.12166468302409 | 29.557206047905815 | None | None | None |
| sigmoid2 | 20000 | 9 | 29.947619756062824 | 31.482887479994034 | None | None | None |

RGB/depth stage probes use the first9 TEST cameras (partial); geometric forensic probes separately span9 evenly spaced TEST timestamps. These are not substitutes for full TEST metrics.

## Forensic stage probes (transverse,9 evenly spaced TEST timestamps)

### Fine 10000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-9",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_9/run_01/transverse",
  "checkpoint_iteration": 10000,
  "read_only": true,
  "model_sha256": "a37e2f843a04383710b4790fc4a895e5a6fafc7536f86caaab1044dcacbc515f",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.40455485390545876,
    "sample_HD95_pred_to_GT": 1.5086497913461168,
    "CH_GT_to_pred": 0.12260210899240051,
    "HD95_GT_to_pred": 0.7372478302782154,
    "sample_outlier_fraction": 0.2702740885889155
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 8640,
      "particles": 320
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285
    },
    {
      "node": 325,
      "outlier_samples": 6721,
      "particles": 249
    },
    {
      "node": 788,
      "outlier_samples": 6588,
      "particles": 244
    },
    {
      "node": 1516,
      "outlier_samples": 6570,
      "particles": 281
    },
    {
      "node": 1235,
      "outlier_samples": 6516,
      "particles": 362
    },
    {
      "node": 950,
      "outlier_samples": 6318,
      "particles": 234
    },
    {
      "node": 1326,
      "outlier_samples": 6318,
      "particles": 234
    },
    {
      "node": 1094,
      "outlier_samples": 6102,
      "particles": 226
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
      "node": 595,
      "outlier_samples": 5985,
      "particles": 331
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220
    },
    {
      "node": 1003,
      "outlier_samples": 5859,
      "particles": 217
    },
    {
      "node": 618,
      "outlier_samples": 5859,
      "particles": 217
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
      "node": 770,
      "outlier_samples": 5670,
      "particles": 210
    },
    {
      "node": 1456,
      "outlier_samples": 5643,
      "particles": 209
    },
    {
      "node": 815,
      "outlier_samples": 5634,
      "particles": 209
    },
    {
      "node": 117,
      "outlier_samples": 5616,
      "particles": 208
    },
    {
      "node": 1374,
      "outlier_samples": 5539,
      "particles": 299
    },
    {
      "node": 869,
      "outlier_samples": 5508,
      "particles": 204
    },
    {
      "node": 279,
      "outlier_samples": 5508,
      "particles": 204
    },
    {
      "node": 394,
      "outlier_samples": 5481,
      "particles": 203
    },
    {
      "node": 632,
      "outlier_samples": 5445,
      "particles": 194
    },
    {
      "node": 1426,
      "outlier_samples": 5418,
      "particles": 301
    },
    {
      "node": 805,
      "outlier_samples": 5346,
      "particles": 198
    },
    {
      "node": 413,
      "outlier_samples": 5346,
      "particles": 261
    },
    {
      "node": 237,
      "outlier_samples": 5328,
      "particles": 251
    }
  ]
}

```
### Fine 11000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-9",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_9/run_01/transverse",
  "checkpoint_iteration": 11000,
  "read_only": true,
  "model_sha256": "bd58f6d91fc2e63f0e65a36c352df084dc9d9066cd054c9a6478b392830bd7fb",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.06894711424985082,
    "sample_HD95_pred_to_GT": 0.5095937925015607,
    "CH_GT_to_pred": 0.07359312210637474,
    "HD95_GT_to_pred": 0.6621021010428233,
    "sample_outlier_fraction": 0.06616328067545209
  },
  "top_nodes": [
    {
      "node": 1147,
      "outlier_samples": 10868,
      "particles": 365
    },
    {
      "node": 1335,
      "outlier_samples": 9756,
      "particles": 314
    },
    {
      "node": 409,
      "outlier_samples": 9696,
      "particles": 309
    },
    {
      "node": 1241,
      "outlier_samples": 8744,
      "particles": 294
    },
    {
      "node": 578,
      "outlier_samples": 5611,
      "particles": 268
    },
    {
      "node": 1062,
      "outlier_samples": 5500,
      "particles": 216
    },
    {
      "node": 301,
      "outlier_samples": 5210,
      "particles": 344
    },
    {
      "node": 44,
      "outlier_samples": 4979,
      "particles": 454
    },
    {
      "node": 1362,
      "outlier_samples": 4506,
      "particles": 339
    },
    {
      "node": 1184,
      "outlier_samples": 4446,
      "particles": 419
    },
    {
      "node": 1117,
      "outlier_samples": 3228,
      "particles": 424
    },
    {
      "node": 1446,
      "outlier_samples": 3016,
      "particles": 237
    },
    {
      "node": 1079,
      "outlier_samples": 2930,
      "particles": 242
    },
    {
      "node": 893,
      "outlier_samples": 2878,
      "particles": 363
    },
    {
      "node": 871,
      "outlier_samples": 2798,
      "particles": 329
    },
    {
      "node": 1286,
      "outlier_samples": 2684,
      "particles": 326
    },
    {
      "node": 1320,
      "outlier_samples": 2676,
      "particles": 170
    },
    {
      "node": 463,
      "outlier_samples": 2492,
      "particles": 222
    },
    {
      "node": 994,
      "outlier_samples": 2475,
      "particles": 186
    },
    {
      "node": 59,
      "outlier_samples": 2466,
      "particles": 106
    },
    {
      "node": 1201,
      "outlier_samples": 2371,
      "particles": 247
    },
    {
      "node": 1345,
      "outlier_samples": 2285,
      "particles": 165
    },
    {
      "node": 1538,
      "outlier_samples": 2284,
      "particles": 204
    },
    {
      "node": 66,
      "outlier_samples": 2266,
      "particles": 180
    },
    {
      "node": 153,
      "outlier_samples": 2261,
      "particles": 211
    },
    {
      "node": 1763,
      "outlier_samples": 2244,
      "particles": 90
    },
    {
      "node": 405,
      "outlier_samples": 2242,
      "particles": 208
    },
    {
      "node": 175,
      "outlier_samples": 2163,
      "particles": 168
    },
    {
      "node": 675,
      "outlier_samples": 2157,
      "particles": 342
    },
    {
      "node": 1620,
      "outlier_samples": 2138,
      "particles": 235
    }
  ]
}

```
### Fine 20000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-9",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_9/run_01/transverse",
  "checkpoint_iteration": 20000,
  "read_only": true,
  "model_sha256": "a3d6dad332cca58cbf62e1c61d4bf9e9c196fcb8f93fb198c4fc55c305de22c1",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.05997612736850685,
    "sample_HD95_pred_to_GT": 0.5111645427303747,
    "CH_GT_to_pred": 0.06037044134292597,
    "HD95_GT_to_pred": 0.6326687577622572,
    "sample_outlier_fraction": 0.06086851772675329
  },
  "top_nodes": [
    {
      "node": 1147,
      "outlier_samples": 10511,
      "particles": 365
    },
    {
      "node": 1241,
      "outlier_samples": 10341,
      "particles": 294
    },
    {
      "node": 1335,
      "outlier_samples": 9322,
      "particles": 314
    },
    {
      "node": 428,
      "outlier_samples": 9106,
      "particles": 274
    },
    {
      "node": 409,
      "outlier_samples": 8579,
      "particles": 309
    },
    {
      "node": 1291,
      "outlier_samples": 8410,
      "particles": 324
    },
    {
      "node": 1230,
      "outlier_samples": 7985,
      "particles": 301
    },
    {
      "node": 1620,
      "outlier_samples": 7769,
      "particles": 235
    },
    {
      "node": 44,
      "outlier_samples": 7274,
      "particles": 454
    },
    {
      "node": 578,
      "outlier_samples": 6883,
      "particles": 268
    },
    {
      "node": 1077,
      "outlier_samples": 6645,
      "particles": 204
    },
    {
      "node": 1961,
      "outlier_samples": 6587,
      "particles": 206
    },
    {
      "node": 176,
      "outlier_samples": 6565,
      "particles": 259
    },
    {
      "node": 1425,
      "outlier_samples": 6491,
      "particles": 290
    },
    {
      "node": 463,
      "outlier_samples": 6384,
      "particles": 222
    },
    {
      "node": 1446,
      "outlier_samples": 6341,
      "particles": 237
    },
    {
      "node": 1405,
      "outlier_samples": 6225,
      "particles": 296
    },
    {
      "node": 1062,
      "outlier_samples": 6031,
      "particles": 216
    },
    {
      "node": 1538,
      "outlier_samples": 5567,
      "particles": 204
    },
    {
      "node": 301,
      "outlier_samples": 5030,
      "particles": 344
    },
    {
      "node": 1201,
      "outlier_samples": 4644,
      "particles": 247
    },
    {
      "node": 1362,
      "outlier_samples": 4515,
      "particles": 339
    },
    {
      "node": 1117,
      "outlier_samples": 4290,
      "particles": 424
    },
    {
      "node": 893,
      "outlier_samples": 4272,
      "particles": 363
    },
    {
      "node": 1079,
      "outlier_samples": 4177,
      "particles": 242
    },
    {
      "node": 482,
      "outlier_samples": 4144,
      "particles": 265
    },
    {
      "node": 1184,
      "outlier_samples": 4142,
      "particles": 419
    },
    {
      "node": 556,
      "outlier_samples": 4104,
      "particles": 251
    },
    {
      "node": 675,
      "outlier_samples": 4099,
      "particles": 342
    },
    {
      "node": 346,
      "outlier_samples": 3684,
      "particles": 225
    }
  ]
}

```
### Fine 30000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-9",
  "run": "/home/robot/thanhnc/colongraph/experiments/sc16_v6_9/run_01/transverse",
  "checkpoint_iteration": 30000,
  "read_only": true,
  "model_sha256": "5fc2e928209cf294dc5481ec82a58d270c05ce954406fb5ef85b9c79dbefb1ba",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.06032501320487322,
    "sample_HD95_pred_to_GT": 0.5106446203366207,
    "CH_GT_to_pred": 0.058810815399277065,
    "HD95_GT_to_pred": 0.6253076926704135,
    "sample_outlier_fraction": 0.061329074632216436
  },
  "top_nodes": [
    {
      "node": 1147,
      "outlier_samples": 11253,
      "particles": 365
    },
    {
      "node": 1241,
      "outlier_samples": 10489,
      "particles": 294
    },
    {
      "node": 1335,
      "outlier_samples": 9954,
      "particles": 314
    },
    {
      "node": 428,
      "outlier_samples": 9587,
      "particles": 274
    },
    {
      "node": 1291,
      "outlier_samples": 9340,
      "particles": 324
    },
    {
      "node": 409,
      "outlier_samples": 8948,
      "particles": 309
    },
    {
      "node": 1230,
      "outlier_samples": 8406,
      "particles": 301
    },
    {
      "node": 1620,
      "outlier_samples": 7934,
      "particles": 235
    },
    {
      "node": 44,
      "outlier_samples": 7778,
      "particles": 454
    },
    {
      "node": 1405,
      "outlier_samples": 7219,
      "particles": 296
    },
    {
      "node": 578,
      "outlier_samples": 7166,
      "particles": 268
    },
    {
      "node": 1077,
      "outlier_samples": 7048,
      "particles": 204
    },
    {
      "node": 1446,
      "outlier_samples": 6936,
      "particles": 237
    },
    {
      "node": 1961,
      "outlier_samples": 6904,
      "particles": 206
    },
    {
      "node": 1425,
      "outlier_samples": 6831,
      "particles": 290
    },
    {
      "node": 176,
      "outlier_samples": 6819,
      "particles": 259
    },
    {
      "node": 463,
      "outlier_samples": 6816,
      "particles": 222
    },
    {
      "node": 1538,
      "outlier_samples": 6085,
      "particles": 204
    },
    {
      "node": 1062,
      "outlier_samples": 5855,
      "particles": 216
    },
    {
      "node": 301,
      "outlier_samples": 5714,
      "particles": 344
    },
    {
      "node": 1201,
      "outlier_samples": 4993,
      "particles": 247
    },
    {
      "node": 1362,
      "outlier_samples": 4985,
      "particles": 339
    },
    {
      "node": 1117,
      "outlier_samples": 4636,
      "particles": 424
    },
    {
      "node": 556,
      "outlier_samples": 4615,
      "particles": 251
    },
    {
      "node": 675,
      "outlier_samples": 4563,
      "particles": 342
    },
    {
      "node": 893,
      "outlier_samples": 4388,
      "particles": 363
    },
    {
      "node": 482,
      "outlier_samples": 4363,
      "particles": 265
    },
    {
      "node": 1184,
      "outlier_samples": 4338,
      "particles": 419
    },
    {
      "node": 1079,
      "outlier_samples": 4192,
      "particles": 242
    },
    {
      "node": 1857,
      "outlier_samples": 3970,
      "particles": 238
    }
  ]
}

```

## Implementation audit

# SC16_v6_9 implementation audit

This source implements the four v6.9 rules in `task_specification_v6_9.md`.
It starts from the installed v6.8 source and restores the v6.7 node gate.

- Geometry: 2000 deterministic FPS plus400 distinct coarse-gradient importance
  particles; appearance: immutable2000 FPS nodes. Importance uses all coarse
  TRAIN samples. Canonical Adam moments survive the coarse/fine handoff.
- PCA48 SC16 IDs/weights are built once from the postcoarse geometry K4 and frozen.
  Native G3 repair changes geometry K4 at2k; appearance K4 and SC16 stay frozen.
- The restored10-channel gate is zero at5k and precedes the existing G3 translation
  decoder. Native J8 selection, weights, optimizer and5000..6000 ramp are retained.
- The global v6.8 M2 multiplier and magnitude prior are removed. Standard M2 uses
  actual rendered effective Macro+Harmonic and effective Micro. Extra coupling
  uses raw Macro, and extra prior uses raw Macro+Harmonic, before damping.
- `visibility_guard` stores TRAIN counts, exponential weights, refresh/iteration
  counters in checkpoints. It has no trainable parameters. Scan1 renders each
  TRAIN camera once with the fixed postcoarse model; scan2 reuses the native10k
  boundary counts before boundary Micro factors/U8 insertion. No TEST scan enters
  model initialization, optimization or selection.
- Macro/Harmonic translation alone receives the exact cosine10000..11000 scale;
  direct forward tests distinguish raw fields, effective fields and unchanged
  Micro/rotation/scale. Visibility state is included in the exact model digest.
- Existing v6.8 depth schedule and v6.7 RGB/sampler/boundary/top32 are retained.
  Fresh runs execute100 coarse updates plus30000 fine updates with EMA.005.

## Interpretation limits

The exponential has no count5 cutoff. At count15, u² is approximately0.0000454,
not zero. `edge_u=max(u_i²,u_j²)` sends gradients to both endpoints, including a
well-observed endpoint adjacent to an unseen particle. Shared NodeMLP parameters
also couple particles. The requested equations therefore do not guarantee that
observed motion is mathematically untouched. No extra detach or threshold is used.

Historical forensic correlations do not isolate training causality. Installed
v6.7 and v6.8 both used2000 backbone geometry nodes; v6.8 also restored native K4
repair. Removing the node gate was not the only change affecting sigmoid2.
The prior audit's zero canonical outliers referred to frame0; comparing a static
canonical cloud to all moving TEST frames is a different measurement. Historical
`truly_blind_count` counted unseen particles inside the boundary mask; the new
visibility audit explicitly records unseen particles across the entire cloud.

Old v5_refine/v6.2/v6.3 checkpoints were deleted. Source comparisons and recorded
historical tables cannot replace a per-particle audit of those checkpoints.
Metrics remain the native evaluator: no sample removal, clipping or TEST training.
Final results and subset stage probes are generated after fresh training; reaching
historical targets is an experimental outcome, not a build-time guarantee.

