# SC16_v6_11 — fresh seed 0

100 coarse + 30,000 fine Adam updates. TRAIN only optimization; full TEST evaluation. One gamma-controlled protocol.

## Full metrics

| Metric | transverse | sigmoid2 |
|---|---:|---:|
| TRAIN_PSNR | 42.17663782119751 | 29.814041016593812 |
| TEST_PSNR | 33.58267112731934 | 29.32040786743164 |
| TRAIN_TEST_PSNR_gap | 8.593966693878173 | 0.4936331491621715 |
| Fold_RGB_PSNR | 28.176671829223633 | 30.644010172949898 |
| SSIM | 0.9499069401621818 | 0.7560403032435311 |
| LPIPS_A | 0.24734116591513156 | 0.3568331313629945 |
| LPIPS_V | 0.36555320233106614 | 0.39751855035622913 |
| Depth_MSE_raw | 0.027300548693165182 | N/A |
| Depth_MSE_normalized | 0.0015457183875332702 | 0.009552598264740987 |
| Fold_Depth_RMSE | 0.348941830471158 | N/A |
| Fold_Depth_RMSE_normalized | 0.04176393195055425 | 0.15710120110048187 |
| Prior_Depth_MSE_raw | N/A | 17547.915079752605 |
| Prior_Fold_Depth_RMSE | N/A | 226.4831797281901 |
| CH | 0.1356229269674658 | N/A |
| CH_pred_to_GT | 0.09090158172116042 | N/A |
| CH_GT_to_pred | 0.04472134524630539 | N/A |
| HD95 | 0.7251704342506616 | N/A |
| HD95_pred_to_GT | 0.7251704342506616 | N/A |
| HD95_GT_to_pred | 0.5359785357349309 | N/A |
| FPS | 95.26787969522852 | 65.63871611244859 |
| CUDA_FPS | 95.49281296658155 | 65.72643790359811 |
| peak_VRAM_MiB | 1378.48193359375 | 1763.1279296875 |
| training_wall_seconds | 3030.3390635149844 | 4583.041694691987 |
| gamma_auto | 0.9995195009511122 | 2.9279212230287517e-12 |
| boundary_count | 57667 | 107938 |
| blind_locked_count | 31879 | 55135 |
| truly_blind_count | 31879 | 55135 |
| admitted_count | 25788 | 52803 |
| truly_blind_all_particles | 108371 | 62506 |

## transverse — primary_targets

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 33.582671 | >= 34.55 | False |
| Fold_RGB_PSNR | 28.176672 | >= 29.5 | False |
| CH_pred_to_GT | 0.090902 | <= 0.025 | False |
| CH_GT_to_pred | 0.044721 | <= 0.04 | False |
| HD95_pred_to_GT | 0.725170 | <= 0.25 | False |

## transverse — historical_secondary

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| Depth_MSE_raw | 0.027301 | <= 0.025 | False |
| Depth_MSE_normalized | 0.001546 | <= 0.00031 | False |

## sigmoid2 — primary_targets

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 29.320408 | >= 29.22 | True |
| Fold_RGB_PSNR | 30.644010 | >= 30.57 | True |

## sigmoid2 — historical_secondary

| Metric | Value | Target | Pass |
|---|---:|---:|---|
| Fold_RGB_PSNR | 30.644010 | >= 30.57 | True |
| LPIPS_A | 0.356833 | <= 0.348 | False |

## Compared with measured prior runs

| Scene | Baseline | Metric | Before | v6.11 | Delta |
|---|---|---|---:|---:|---:|
| transverse | v6.4 J8 | TEST_PSNR | 34.639143 | 33.582671 | -1.056472 |
| transverse | v6.4 J8 | Fold_RGB_PSNR | 29.626701 | 28.176672 | -1.450029 |
| transverse | v6.4 J8 | LPIPS_A | 0.247252 | 0.247341 | +0.000090 |
| transverse | v6.4 J8 | Depth_MSE_raw | 0.026432 | 0.027301 | +0.000868 |
| transverse | v6.4 J8 | Depth_MSE_normalized | 0.000616 | 0.001546 | +0.000930 |
| transverse | v6.4 J8 | CH | 0.373947 | 0.135623 | -0.238324 |
| transverse | v6.4 J8 | CH_pred_to_GT | 0.324437 | 0.090902 | -0.233535 |
| transverse | v6.4 J8 | CH_GT_to_pred | 0.049511 | 0.044721 | -0.004789 |
| transverse | v6.4 J8 | HD95 | 1.460937 | 0.725170 | -0.735767 |
| transverse | v6.4 J8 | HD95_pred_to_GT | 1.460937 | 0.725170 | -0.735767 |
| transverse | v6.4 J8 | HD95_GT_to_pred | 0.539095 | 0.535979 | -0.003117 |
| transverse | v6.6 | TEST_PSNR | 33.642429 | 33.582671 | -0.059758 |
| transverse | v6.6 | Fold_RGB_PSNR | 28.121242 | 28.176672 | +0.055430 |
| transverse | v6.6 | LPIPS_A | 0.275996 | 0.247341 | -0.028655 |
| transverse | v6.6 | Depth_MSE_raw | 0.060726 | 0.027301 | -0.033426 |
| transverse | v6.6 | Depth_MSE_normalized | 0.000794 | 0.001546 | +0.000752 |
| transverse | v6.6 | CH | 0.809442 | 0.135623 | -0.673819 |
| transverse | v6.6 | CH_pred_to_GT | 0.769790 | 0.090902 | -0.678888 |
| transverse | v6.6 | CH_GT_to_pred | 0.039652 | 0.044721 | +0.005070 |
| transverse | v6.6 | HD95 | 2.051240 | 0.725170 | -1.326069 |
| transverse | v6.6 | HD95_pred_to_GT | 2.051240 | 0.725170 | -1.326069 |
| transverse | v6.6 | HD95_GT_to_pred | 0.496729 | 0.535979 | +0.039250 |
| transverse | v6.7 | TEST_PSNR | 34.593518 | 33.582671 | -1.010847 |
| transverse | v6.7 | Fold_RGB_PSNR | 29.709284 | 28.176672 | -1.532612 |
| transverse | v6.7 | LPIPS_A | 0.238420 | 0.247341 | +0.008921 |
| transverse | v6.7 | Depth_MSE_raw | 0.027698 | 0.027301 | -0.000398 |
| transverse | v6.7 | Depth_MSE_normalized | 0.000348 | 0.001546 | +0.001198 |
| transverse | v6.7 | CH | 0.851887 | 0.135623 | -0.716264 |
| transverse | v6.7 | CH_pred_to_GT | 0.815641 | 0.090902 | -0.724740 |
| transverse | v6.7 | CH_GT_to_pred | 0.036246 | 0.044721 | +0.008476 |
| transverse | v6.7 | HD95 | 2.299794 | 0.725170 | -1.574624 |
| transverse | v6.7 | HD95_pred_to_GT | 2.299794 | 0.725170 | -1.574624 |
| transverse | v6.7 | HD95_GT_to_pred | 0.474178 | 0.535979 | +0.061800 |
| transverse | v6.8 | TEST_PSNR | 31.796907 | 33.582671 | +1.785764 |
| transverse | v6.8 | Fold_RGB_PSNR | 27.404999 | 28.176672 | +0.771673 |
| transverse | v6.8 | LPIPS_A | 0.229085 | 0.247341 | +0.018256 |
| transverse | v6.8 | Depth_MSE_raw | 0.037122 | 0.027301 | -0.009821 |
| transverse | v6.8 | Depth_MSE_normalized | 0.000476 | 0.001546 | +0.001070 |
| transverse | v6.8 | CH | 0.097868 | 0.135623 | +0.037755 |
| transverse | v6.8 | CH_pred_to_GT | 0.031518 | 0.090902 | +0.059383 |
| transverse | v6.8 | CH_GT_to_pred | 0.066349 | 0.044721 | -0.021628 |
| transverse | v6.8 | HD95 | 0.661733 | 0.725170 | +0.063437 |
| transverse | v6.8 | HD95_pred_to_GT | 0.369010 | 0.725170 | +0.356161 |
| transverse | v6.8 | HD95_GT_to_pred | 0.661733 | 0.535979 | -0.125754 |
| transverse | v6.9 | TEST_PSNR | 32.998482 | 33.582671 | +0.584189 |
| transverse | v6.9 | Fold_RGB_PSNR | 28.159539 | 28.176672 | +0.017132 |
| transverse | v6.9 | LPIPS_A | 0.233807 | 0.247341 | +0.013534 |
| transverse | v6.9 | Depth_MSE_raw | 0.026005 | 0.027301 | +0.001295 |
| transverse | v6.9 | Depth_MSE_normalized | 0.000319 | 0.001546 | +0.001226 |
| transverse | v6.9 | CH | 0.118588 | 0.135623 | +0.017035 |
| transverse | v6.9 | CH_pred_to_GT | 0.059289 | 0.090902 | +0.031612 |
| transverse | v6.9 | CH_GT_to_pred | 0.059299 | 0.044721 | -0.014578 |
| transverse | v6.9 | HD95 | 0.682305 | 0.725170 | +0.042866 |
| transverse | v6.9 | HD95_pred_to_GT | 0.503562 | 0.725170 | +0.221609 |
| transverse | v6.9 | HD95_GT_to_pred | 0.627080 | 0.535979 | -0.091102 |
| transverse | v6.10 | TEST_PSNR | 33.906160 | 33.582671 | -0.323489 |
| transverse | v6.10 | Fold_RGB_PSNR | 28.365967 | 28.176672 | -0.189296 |
| transverse | v6.10 | LPIPS_A | 0.237954 | 0.247341 | +0.009387 |
| transverse | v6.10 | Depth_MSE_raw | 0.028255 | 0.027301 | -0.000954 |
| transverse | v6.10 | Depth_MSE_normalized | 0.000348 | 0.001546 | +0.001198 |
| transverse | v6.10 | CH | 0.322719 | 0.135623 | -0.187096 |
| transverse | v6.10 | CH_pred_to_GT | 0.276232 | 0.090902 | -0.185330 |
| transverse | v6.10 | CH_GT_to_pred | 0.046488 | 0.044721 | -0.001766 |
| transverse | v6.10 | HD95 | 1.447818 | 0.725170 | -0.722647 |
| transverse | v6.10 | HD95_pred_to_GT | 1.447818 | 0.725170 | -0.722647 |
| transverse | v6.10 | HD95_GT_to_pred | 0.548244 | 0.535979 | -0.012266 |
| sigmoid2 | v6.4 J8 | TEST_PSNR | 29.196771 | 29.320408 | +0.123637 |
| sigmoid2 | v6.4 J8 | Fold_RGB_PSNR | 30.535785 | 30.644010 | +0.108225 |
| sigmoid2 | v6.4 J8 | LPIPS_A | 0.367822 | 0.356833 | -0.010989 |
| sigmoid2 | v6.4 J8 | Depth_MSE_normalized | 0.008766 | 0.009553 | +0.000787 |
| sigmoid2 | v6.6 | TEST_PSNR | 29.285537 | 29.320408 | +0.034871 |
| sigmoid2 | v6.6 | Fold_RGB_PSNR | 30.494531 | 30.644010 | +0.149479 |
| sigmoid2 | v6.6 | LPIPS_A | 0.364409 | 0.356833 | -0.007576 |
| sigmoid2 | v6.6 | Depth_MSE_normalized | 0.010206 | 0.009553 | -0.000654 |
| sigmoid2 | v6.7 | TEST_PSNR | 29.266947 | 29.320408 | +0.053461 |
| sigmoid2 | v6.7 | Fold_RGB_PSNR | 30.558731 | 30.644010 | +0.085279 |
| sigmoid2 | v6.7 | LPIPS_A | 0.366862 | 0.356833 | -0.010029 |
| sigmoid2 | v6.7 | Depth_MSE_normalized | 0.008839 | 0.009553 | +0.000713 |
| sigmoid2 | v6.8 | TEST_PSNR | 29.166714 | 29.320408 | +0.153694 |
| sigmoid2 | v6.8 | Fold_RGB_PSNR | 30.503123 | 30.644010 | +0.140887 |
| sigmoid2 | v6.8 | LPIPS_A | 0.369638 | 0.356833 | -0.012805 |
| sigmoid2 | v6.8 | Depth_MSE_normalized | 0.009501 | 0.009553 | +0.000051 |
| sigmoid2 | v6.9 | TEST_PSNR | 29.126938 | 29.320408 | +0.193470 |
| sigmoid2 | v6.9 | Fold_RGB_PSNR | 30.383658 | 30.644010 | +0.260353 |
| sigmoid2 | v6.9 | LPIPS_A | 0.375837 | 0.356833 | -0.019003 |
| sigmoid2 | v6.9 | Depth_MSE_normalized | 0.010513 | 0.009553 | -0.000961 |
| sigmoid2 | v6.10 | TEST_PSNR | 29.224629 | 29.320408 | +0.095779 |
| sigmoid2 | v6.10 | Fold_RGB_PSNR | 30.582878 | 30.644010 | +0.061132 |
| sigmoid2 | v6.10 | LPIPS_A | 0.364696 | 0.356833 | -0.007863 |
| sigmoid2 | v6.10 | Depth_MSE_normalized | 0.009090 | 0.009553 | +0.000462 |

## Protocol and interpretation

2000 deterministic FPS geometry +2000 appearance nodes. Exact v6.10 G3/10-channel gate/J8 backbone, K4 repair OFF. Standard M2 only, no extra Macro magnitude loss.
Native TRAIN radii counts only, scanned after coarse100 and on the underlying fine10000 model before selector admission. Node confidence = clamp(K4-weighted mean count/6)*clamp(K4-weighted fraction count>=3/.25). Initial K4 IDs/weights fixed.
One detached hop after G3 decoder and before J8, using4 Euclidean nearest nodes from confidence>=.8 (fallback top50% only if fewer than16 trusted). Exact node confidence1 stays unchanged. No particle propagation or canonical forward correction.
K4-inherited effective node confidence multiplies J8 residual logits and U8 displacement. Active-gamma U8 score multiplies node confidence and accepts only parents with confidence>=.8, requiring150 structurally feasible controllers for active gamma. Gamma<1e-6 bypasses all new forward and selector changes exactly.
Depth, RGB, sampler, top32, Micro boundary, canonical Adam moments and EMA.005 retain v6.10 schedules. Raw/tail/flatness zero through10k then cosine ramp to .30/.04/.0005*gamma at11500 and hold.
Native radii measure projected footprint/culling, not alpha occlusion. Detach blocks new neighbor-source gradients, not shared-network/G3/M2 coupling. Euclidean trusted neighbors are not guaranteed to belong to the same anatomical fold.
CH is the sum of directional mean squared NN distances; HD95 is max directional95th percentile per frame, averaged across TEST. All native positive-opacity Gaussian samples included. C3VD depth is a monocular prior, physical millimetres unverified. FPS is render-only; VRAM is training PyTorch peak allocated.
truly_blind_count is the historical boundary-only count; truly_blind_all_particles counts all TRAIN-unseen particles. Neither uses TEST visibility.

## Stage probes (diagnostic subsets; final table above uses all TEST frames)

| Scene | Fine step | TEST frames | PSNR | Fold PSNR | Depth MSE raw | CH | HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| transverse | 10000 | 9 | 25.7874272664388 | 23.408587137858074 | 0.8117173645231459 | 0.38878622893289594 | 1.0899933769690164 |
| transverse | 11000 | 9 | 28.787219789293076 | 24.883351008097332 | 0.17404376135932076 | 0.19447262436345406 | 0.8745858996002341 |
| transverse | 20000 | 9 | 31.759889390733505 | 26.418248918321396 | 0.03524513294299444 | 0.14725060536210408 | 0.7697218344029676 |
| sigmoid2 | 10000 | 9 | 28.738763597276474 | 30.405634350246853 | None | None | None |
| sigmoid2 | 11000 | 9 | 28.788625929090713 | 30.38847584194607 | None | None | None |
| sigmoid2 | 20000 | 9 | 30.138271119859482 | 31.715155919392902 | None | None | None |

RGB/depth stage probes use the first9 TEST cameras (partial); geometric forensic probes separately span9 evenly spaced TEST timestamps. These are not substitutes for full TEST metrics.

## Forensic stage probes (transverse,9 evenly spaced TEST timestamps)

### Fine 10000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-11",
  "run": "/media/robot/data_00/colongraph_experiments/sc16_v6_11/run_01/transverse",
  "checkpoint_iteration": 10000,
  "read_only": true,
  "model_sha256": "bee4241c7805c4f1a65ff53796b79857eee9c00284836c398d57c20330bb338e",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.21649904107298468,
    "sample_HD95_pred_to_GT": 1.0116030515757815,
    "CH_GT_to_pred": 0.1320030855142811,
    "HD95_GT_to_pred": 0.7761295209614925,
    "sample_outlier_fraction": 0.22830542861795675
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 9234,
      "particles": 342,
      "confidence": 0.0
    },
    {
      "node": 805,
      "outlier_samples": 8424,
      "particles": 281,
      "confidence": 0.0
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285,
      "confidence": 0.0
    },
    {
      "node": 769,
      "outlier_samples": 6399,
      "particles": 237,
      "confidence": 0.0
    },
    {
      "node": 1326,
      "outlier_samples": 6372,
      "particles": 236,
      "confidence": 0.0
    },
    {
      "node": 949,
      "outlier_samples": 6318,
      "particles": 234,
      "confidence": 0.0
    },
    {
      "node": 1092,
      "outlier_samples": 6102,
      "particles": 226,
      "confidence": 0.0
    },
    {
      "node": 1059,
      "outlier_samples": 6021,
      "particles": 223,
      "confidence": 0.0
    },
    {
      "node": 1003,
      "outlier_samples": 5967,
      "particles": 221,
      "confidence": 0.0
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220,
      "confidence": 0.0
    },
    {
      "node": 788,
      "outlier_samples": 5894,
      "particles": 244,
      "confidence": 0.0
    },
    {
      "node": 619,
      "outlier_samples": 5859,
      "particles": 217,
      "confidence": 0.0
    },
    {
      "node": 153,
      "outlier_samples": 5697,
      "particles": 211,
      "confidence": 0.0
    },
    {
      "node": 1456,
      "outlier_samples": 5670,
      "particles": 210,
      "confidence": 0.0
    },
    {
      "node": 793,
      "outlier_samples": 5670,
      "particles": 210,
      "confidence": 0.0
    },
    {
      "node": 117,
      "outlier_samples": 5562,
      "particles": 208,
      "confidence": 0.0
    },
    {
      "node": 279,
      "outlier_samples": 5508,
      "particles": 204,
      "confidence": 0.0
    },
    {
      "node": 394,
      "outlier_samples": 5481,
      "particles": 203,
      "confidence": 0.0
    },
    {
      "node": 1357,
      "outlier_samples": 5400,
      "particles": 200,
      "confidence": 0.0
    },
    {
      "node": 735,
      "outlier_samples": 5327,
      "particles": 162,
      "confidence": 0.0
    },
    {
      "node": 312,
      "outlier_samples": 5319,
      "particles": 150,
      "confidence": 0.0
    },
    {
      "node": 1211,
      "outlier_samples": 5319,
      "particles": 197,
      "confidence": 0.0
    },
    {
      "node": 605,
      "outlier_samples": 5132,
      "particles": 216,
      "confidence": 0.0
    },
    {
      "node": 376,
      "outlier_samples": 5103,
      "particles": 189,
      "confidence": 0.0
    },
    {
      "node": 634,
      "outlier_samples": 5058,
      "particles": 187,
      "confidence": 0.0
    },
    {
      "node": 1472,
      "outlier_samples": 5049,
      "particles": 187,
      "confidence": 0.0
    },
    {
      "node": 1289,
      "outlier_samples": 5049,
      "particles": 187,
      "confidence": 0.0
    },
    {
      "node": 994,
      "outlier_samples": 5022,
      "particles": 186,
      "confidence": 0.0
    },
    {
      "node": 380,
      "outlier_samples": 5022,
      "particles": 186,
      "confidence": 0.0
    },
    {
      "node": 1145,
      "outlier_samples": 5022,
      "particles": 186,
      "confidence": 0.0
    }
  ],
  "named_nodes": {
    "832": {
      "confidence": 0.0,
      "outlier_samples": 9234,
      "source_ids": [
        1835,
        276,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "805": {
      "confidence": 0.0,
      "outlier_samples": 8424,
      "source_ids": [
        1835,
        276,
        979,
        653
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "289": {
      "confidence": 0.0,
      "outlier_samples": 7695,
      "source_ids": [
        1835,
        276,
        979,
        899
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "325": {
      "confidence": 0.0,
      "outlier_samples": 1156,
      "source_ids": [
        276,
        1835,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "788": {
      "confidence": 0.0,
      "outlier_samples": 5894,
      "source_ids": [
        1513,
        80,
        1558,
        1033
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "769": {
      "confidence": 0.0,
      "outlier_samples": 6399,
      "source_ids": [
        1513,
        1558,
        80,
        1033
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1326": {
      "confidence": 0.0,
      "outlier_samples": 6372,
      "source_ids": [
        1835,
        276,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "950": {
      "confidence": 1.0,
      "outlier_samples": 40,
      "source_ids": [
        950,
        1752,
        627,
        10
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1094": {
      "confidence": 0.0,
      "outlier_samples": 1015,
      "source_ids": [
        1959,
        1100,
        375,
        1638
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        0.8260431885719299
      ]
    },
    "607": {
      "confidence": 0.0,
      "outlier_samples": 94,
      "source_ids": [
        276,
        1835,
        653,
        1125
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1058": {
      "confidence": 1.0,
      "outlier_samples": 179,
      "source_ids": [
        1058,
        1027,
        46,
        389
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    }
  }
}

```
### Fine 11000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-11",
  "run": "/media/robot/data_00/colongraph_experiments/sc16_v6_11/run_01/transverse",
  "checkpoint_iteration": 11000,
  "read_only": true,
  "model_sha256": "bcb39f9c6733dcff2f7184bf90f1e4f7e620fedd0e75a83e8d1245278b87b880",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.13034690981414965,
    "sample_HD95_pred_to_GT": 0.8232848591468807,
    "CH_GT_to_pred": 0.059996407292409105,
    "HD95_GT_to_pred": 0.5991620609207198,
    "sample_outlier_fraction": 0.12921570134223276
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 9234,
      "particles": 342,
      "confidence": 0.0
    },
    {
      "node": 805,
      "outlier_samples": 8523,
      "particles": 281,
      "confidence": 0.0
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285,
      "confidence": 0.0
    },
    {
      "node": 788,
      "outlier_samples": 6586,
      "particles": 244,
      "confidence": 0.0
    },
    {
      "node": 769,
      "outlier_samples": 6399,
      "particles": 237,
      "confidence": 0.0
    },
    {
      "node": 1326,
      "outlier_samples": 6372,
      "particles": 236,
      "confidence": 0.0
    },
    {
      "node": 949,
      "outlier_samples": 6318,
      "particles": 234,
      "confidence": 0.0
    },
    {
      "node": 1237,
      "outlier_samples": 6228,
      "particles": 476,
      "confidence": 0.0
    },
    {
      "node": 1003,
      "outlier_samples": 6183,
      "particles": 221,
      "confidence": 0.0
    },
    {
      "node": 1092,
      "outlier_samples": 6102,
      "particles": 226,
      "confidence": 0.0
    },
    {
      "node": 1059,
      "outlier_samples": 6021,
      "particles": 223,
      "confidence": 0.0
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220,
      "confidence": 0.0
    },
    {
      "node": 619,
      "outlier_samples": 5859,
      "particles": 217,
      "confidence": 0.0
    },
    {
      "node": 153,
      "outlier_samples": 5706,
      "particles": 211,
      "confidence": 0.0
    },
    {
      "node": 793,
      "outlier_samples": 5670,
      "particles": 210,
      "confidence": 0.0
    },
    {
      "node": 1456,
      "outlier_samples": 5670,
      "particles": 210,
      "confidence": 0.0
    },
    {
      "node": 117,
      "outlier_samples": 5615,
      "particles": 208,
      "confidence": 0.0
    },
    {
      "node": 394,
      "outlier_samples": 5544,
      "particles": 203,
      "confidence": 0.0
    },
    {
      "node": 279,
      "outlier_samples": 5508,
      "particles": 204,
      "confidence": 0.0
    },
    {
      "node": 735,
      "outlier_samples": 5508,
      "particles": 162,
      "confidence": 0.0
    },
    {
      "node": 590,
      "outlier_samples": 5454,
      "particles": 171,
      "confidence": 0.0
    },
    {
      "node": 1357,
      "outlier_samples": 5400,
      "particles": 200,
      "confidence": 0.0
    },
    {
      "node": 312,
      "outlier_samples": 5364,
      "particles": 150,
      "confidence": 0.0
    },
    {
      "node": 1211,
      "outlier_samples": 5319,
      "particles": 197,
      "confidence": 0.0
    },
    {
      "node": 634,
      "outlier_samples": 5297,
      "particles": 187,
      "confidence": 0.0
    },
    {
      "node": 317,
      "outlier_samples": 5256,
      "particles": 187,
      "confidence": 0.0
    },
    {
      "node": 1321,
      "outlier_samples": 5128,
      "particles": 500,
      "confidence": 0.0
    },
    {
      "node": 376,
      "outlier_samples": 5103,
      "particles": 189,
      "confidence": 0.0
    },
    {
      "node": 1047,
      "outlier_samples": 5058,
      "particles": 184,
      "confidence": 0.0
    },
    {
      "node": 1289,
      "outlier_samples": 5049,
      "particles": 187,
      "confidence": 0.0
    }
  ],
  "named_nodes": {
    "832": {
      "confidence": 0.0,
      "outlier_samples": 9234,
      "source_ids": [
        1835,
        276,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "805": {
      "confidence": 0.0,
      "outlier_samples": 8523,
      "source_ids": [
        1835,
        276,
        979,
        653
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "289": {
      "confidence": 0.0,
      "outlier_samples": 7695,
      "source_ids": [
        1835,
        276,
        979,
        899
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "325": {
      "confidence": 0.0,
      "outlier_samples": 2165,
      "source_ids": [
        276,
        1835,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "788": {
      "confidence": 0.0,
      "outlier_samples": 6586,
      "source_ids": [
        1513,
        80,
        1558,
        1033
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "769": {
      "confidence": 0.0,
      "outlier_samples": 6399,
      "source_ids": [
        1513,
        1558,
        80,
        1033
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1326": {
      "confidence": 0.0,
      "outlier_samples": 6372,
      "source_ids": [
        1835,
        276,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "950": {
      "confidence": 1.0,
      "outlier_samples": 0,
      "source_ids": [
        950,
        1752,
        627,
        10
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1094": {
      "confidence": 0.0,
      "outlier_samples": 320,
      "source_ids": [
        1959,
        1100,
        375,
        1638
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        0.8260431885719299
      ]
    },
    "607": {
      "confidence": 0.0,
      "outlier_samples": 395,
      "source_ids": [
        276,
        1835,
        653,
        1125
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1058": {
      "confidence": 1.0,
      "outlier_samples": 0,
      "source_ids": [
        1058,
        1027,
        46,
        389
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    }
  }
}

```
### Fine 20000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-11",
  "run": "/media/robot/data_00/colongraph_experiments/sc16_v6_11/run_01/transverse",
  "checkpoint_iteration": 20000,
  "read_only": true,
  "model_sha256": "159b136c8cc58986b8fc013b4731c27404145ad176fd26c080221ef0153ccb0d",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.10404297494967431,
    "sample_HD95_pred_to_GT": 0.7714256168775806,
    "CH_GT_to_pred": 0.04458808744683761,
    "HD95_GT_to_pred": 0.5353446017770682,
    "sample_outlier_fraction": 0.11336720824555144
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 9234,
      "particles": 342,
      "confidence": 0.0
    },
    {
      "node": 805,
      "outlier_samples": 8514,
      "particles": 281,
      "confidence": 0.0
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285,
      "confidence": 0.0
    },
    {
      "node": 788,
      "outlier_samples": 6527,
      "particles": 244,
      "confidence": 0.0
    },
    {
      "node": 769,
      "outlier_samples": 6399,
      "particles": 237,
      "confidence": 0.0
    },
    {
      "node": 1326,
      "outlier_samples": 6372,
      "particles": 236,
      "confidence": 0.0
    },
    {
      "node": 949,
      "outlier_samples": 6318,
      "particles": 234,
      "confidence": 0.0
    },
    {
      "node": 1003,
      "outlier_samples": 6147,
      "particles": 221,
      "confidence": 0.0
    },
    {
      "node": 1237,
      "outlier_samples": 6147,
      "particles": 476,
      "confidence": 0.0
    },
    {
      "node": 1092,
      "outlier_samples": 6102,
      "particles": 226,
      "confidence": 0.0
    },
    {
      "node": 1059,
      "outlier_samples": 6021,
      "particles": 223,
      "confidence": 0.0
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220,
      "confidence": 0.0
    },
    {
      "node": 619,
      "outlier_samples": 5859,
      "particles": 217,
      "confidence": 0.0
    },
    {
      "node": 1426,
      "outlier_samples": 5723,
      "particles": 325,
      "confidence": 0.0
    },
    {
      "node": 153,
      "outlier_samples": 5697,
      "particles": 211,
      "confidence": 0.0
    },
    {
      "node": 793,
      "outlier_samples": 5670,
      "particles": 210,
      "confidence": 0.0
    },
    {
      "node": 1456,
      "outlier_samples": 5670,
      "particles": 210,
      "confidence": 0.0
    },
    {
      "node": 828,
      "outlier_samples": 5623,
      "particles": 312,
      "confidence": 0.0
    },
    {
      "node": 117,
      "outlier_samples": 5607,
      "particles": 208,
      "confidence": 0.0
    },
    {
      "node": 1515,
      "outlier_samples": 5544,
      "particles": 308,
      "confidence": 0.0
    },
    {
      "node": 394,
      "outlier_samples": 5526,
      "particles": 203,
      "confidence": 0.0
    },
    {
      "node": 279,
      "outlier_samples": 5508,
      "particles": 204,
      "confidence": 0.0
    },
    {
      "node": 735,
      "outlier_samples": 5490,
      "particles": 162,
      "confidence": 0.0
    },
    {
      "node": 1357,
      "outlier_samples": 5400,
      "particles": 200,
      "confidence": 0.0
    },
    {
      "node": 312,
      "outlier_samples": 5364,
      "particles": 150,
      "confidence": 0.0
    },
    {
      "node": 1211,
      "outlier_samples": 5319,
      "particles": 197,
      "confidence": 0.0
    },
    {
      "node": 634,
      "outlier_samples": 5271,
      "particles": 187,
      "confidence": 0.0
    },
    {
      "node": 869,
      "outlier_samples": 5249,
      "particles": 197,
      "confidence": 0.0
    },
    {
      "node": 244,
      "outlier_samples": 5238,
      "particles": 393,
      "confidence": 0.0
    },
    {
      "node": 317,
      "outlier_samples": 5220,
      "particles": 187,
      "confidence": 0.0
    }
  ],
  "named_nodes": {
    "832": {
      "confidence": 0.0,
      "outlier_samples": 9234,
      "source_ids": [
        1835,
        276,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "805": {
      "confidence": 0.0,
      "outlier_samples": 8514,
      "source_ids": [
        1835,
        276,
        979,
        653
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "289": {
      "confidence": 0.0,
      "outlier_samples": 7695,
      "source_ids": [
        1835,
        276,
        979,
        899
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "325": {
      "confidence": 0.0,
      "outlier_samples": 4853,
      "source_ids": [
        276,
        1835,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "788": {
      "confidence": 0.0,
      "outlier_samples": 6527,
      "source_ids": [
        1513,
        80,
        1558,
        1033
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "769": {
      "confidence": 0.0,
      "outlier_samples": 6399,
      "source_ids": [
        1513,
        1558,
        80,
        1033
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1326": {
      "confidence": 0.0,
      "outlier_samples": 6372,
      "source_ids": [
        1835,
        276,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "950": {
      "confidence": 1.0,
      "outlier_samples": 0,
      "source_ids": [
        950,
        1752,
        627,
        10
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1094": {
      "confidence": 0.0,
      "outlier_samples": 103,
      "source_ids": [
        1959,
        1100,
        375,
        1638
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        0.8260431885719299
      ]
    },
    "607": {
      "confidence": 0.0,
      "outlier_samples": 2096,
      "source_ids": [
        276,
        1835,
        653,
        1125
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1058": {
      "confidence": 1.0,
      "outlier_samples": 0,
      "source_ids": [
        1058,
        1027,
        46,
        389
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    }
  }
}

```
### Fine 30000

```json
{
  "source": "/home/robot/thanhnc/colongraph/ColonGraph-SC16-v6-11",
  "run": "/media/robot/data_00/colongraph_experiments/sc16_v6_11/run_01/transverse",
  "checkpoint_iteration": 30000,
  "read_only": true,
  "model_sha256": "dcfa6ee745efdb2aabb3f87dcb1202823aa393a7a6221d563803a089c5a4744f",
  "frames": 9,
  "total_TEST": 200,
  "partial": true,
  "threshold": 0.5,
  "point_definition": "Exact baseline/evaluation.py opacity samples, seed1729+TESTidx. No clipping/filtering.",
  "mean_metrics": {
    "sample_CH_pred_to_GT": 0.0923677308732117,
    "sample_HD95_pred_to_GT": 0.7297728461341761,
    "CH_GT_to_pred": 0.044778200066174646,
    "HD95_GT_to_pred": 0.5369042392505334,
    "sample_outlier_fraction": 0.09981800436034793
  },
  "top_nodes": [
    {
      "node": 832,
      "outlier_samples": 9234,
      "particles": 342,
      "confidence": 0.0
    },
    {
      "node": 805,
      "outlier_samples": 8514,
      "particles": 281,
      "confidence": 0.0
    },
    {
      "node": 289,
      "outlier_samples": 7695,
      "particles": 285,
      "confidence": 0.0
    },
    {
      "node": 769,
      "outlier_samples": 6399,
      "particles": 237,
      "confidence": 0.0
    },
    {
      "node": 788,
      "outlier_samples": 6384,
      "particles": 244,
      "confidence": 0.0
    },
    {
      "node": 1326,
      "outlier_samples": 6372,
      "particles": 236,
      "confidence": 0.0
    },
    {
      "node": 949,
      "outlier_samples": 6318,
      "particles": 234,
      "confidence": 0.0
    },
    {
      "node": 1237,
      "outlier_samples": 6147,
      "particles": 476,
      "confidence": 0.0
    },
    {
      "node": 1003,
      "outlier_samples": 6147,
      "particles": 221,
      "confidence": 0.0
    },
    {
      "node": 1092,
      "outlier_samples": 6102,
      "particles": 226,
      "confidence": 0.0
    },
    {
      "node": 1059,
      "outlier_samples": 6021,
      "particles": 223,
      "confidence": 0.0
    },
    {
      "node": 942,
      "outlier_samples": 5940,
      "particles": 220,
      "confidence": 0.0
    },
    {
      "node": 619,
      "outlier_samples": 5859,
      "particles": 217,
      "confidence": 0.0
    },
    {
      "node": 1426,
      "outlier_samples": 5846,
      "particles": 325,
      "confidence": 0.0
    },
    {
      "node": 153,
      "outlier_samples": 5697,
      "particles": 211,
      "confidence": 0.0
    },
    {
      "node": 793,
      "outlier_samples": 5670,
      "particles": 210,
      "confidence": 0.0
    },
    {
      "node": 1456,
      "outlier_samples": 5670,
      "particles": 210,
      "confidence": 0.0
    },
    {
      "node": 117,
      "outlier_samples": 5588,
      "particles": 208,
      "confidence": 0.0
    },
    {
      "node": 1515,
      "outlier_samples": 5544,
      "particles": 308,
      "confidence": 0.0
    },
    {
      "node": 394,
      "outlier_samples": 5526,
      "particles": 203,
      "confidence": 0.0
    },
    {
      "node": 279,
      "outlier_samples": 5508,
      "particles": 204,
      "confidence": 0.0
    },
    {
      "node": 735,
      "outlier_samples": 5490,
      "particles": 162,
      "confidence": 0.0
    },
    {
      "node": 1357,
      "outlier_samples": 5400,
      "particles": 200,
      "confidence": 0.0
    },
    {
      "node": 312,
      "outlier_samples": 5364,
      "particles": 150,
      "confidence": 0.0
    },
    {
      "node": 1211,
      "outlier_samples": 5319,
      "particles": 197,
      "confidence": 0.0
    },
    {
      "node": 634,
      "outlier_samples": 5237,
      "particles": 187,
      "confidence": 0.0
    },
    {
      "node": 1323,
      "outlier_samples": 5220,
      "particles": 290,
      "confidence": 0.0
    },
    {
      "node": 317,
      "outlier_samples": 5220,
      "particles": 187,
      "confidence": 0.0
    },
    {
      "node": 244,
      "outlier_samples": 5211,
      "particles": 393,
      "confidence": 0.0
    },
    {
      "node": 869,
      "outlier_samples": 5160,
      "particles": 197,
      "confidence": 0.0
    }
  ],
  "named_nodes": {
    "832": {
      "confidence": 0.0,
      "outlier_samples": 9234,
      "source_ids": [
        1835,
        276,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "805": {
      "confidence": 0.0,
      "outlier_samples": 8514,
      "source_ids": [
        1835,
        276,
        979,
        653
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "289": {
      "confidence": 0.0,
      "outlier_samples": 7695,
      "source_ids": [
        1835,
        276,
        979,
        899
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "325": {
      "confidence": 0.0,
      "outlier_samples": 4427,
      "source_ids": [
        276,
        1835,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "788": {
      "confidence": 0.0,
      "outlier_samples": 6384,
      "source_ids": [
        1513,
        80,
        1558,
        1033
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "769": {
      "confidence": 0.0,
      "outlier_samples": 6399,
      "source_ids": [
        1513,
        1558,
        80,
        1033
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1326": {
      "confidence": 0.0,
      "outlier_samples": 6372,
      "source_ids": [
        1835,
        276,
        653,
        1406
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "950": {
      "confidence": 1.0,
      "outlier_samples": 0,
      "source_ids": [
        950,
        1752,
        627,
        10
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1094": {
      "confidence": 0.0,
      "outlier_samples": 3,
      "source_ids": [
        1959,
        1100,
        375,
        1638
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        0.8260431885719299
      ]
    },
    "607": {
      "confidence": 0.0,
      "outlier_samples": 1841,
      "source_ids": [
        276,
        1835,
        653,
        1125
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "1058": {
      "confidence": 1.0,
      "outlier_samples": 0,
      "source_ids": [
        1058,
        1027,
        46,
        389
      ],
      "source_confidence": [
        1.0,
        1.0,
        1.0,
        1.0
      ]
    }
  }
}

```

## Implementation audit

# SC16_v6.11 implementation audit

Three replacements only: K4-aggregated native TRAIN confidence; one detached hop
from trusted geometry nodes; removal of particle/canonical propagation. Existing
v6.10 2000-FPS geometry/2000 appearance, G3 decoder,10-channel gate, J8, standard
M2 and depth/RGB/sampler/Micro schedules remain. K4 repair stays OFF.

Counts scan every TRAIN camera once after coarse100 and on the underlying model
at fine10000. No center-frustum or node-center projection is used. Initial K4
weights aggregate mean count and fraction with count>=3. Confidence is exactly
clamp(mean/6)*clamp(fraction/.25). Sources are confidence>=.8; if fewer than16,
the specified fallback takes the top50% confidence nodes. Four Euclidean nearest
sources and normalized inverse-distance weights are stored and checkpointed.

The node operator runs once after the retained G3 translation decoder and before
J8 particle blending. Neighbor motion is detached. K4-inherited effective node
confidence multiplies J8 residual logits and U8 displacement. The10k confidence
refresh precedes U8 selection. For active gamma, U8 score multiplies confidence;
parents must also meet the trusted .8 threshold to make the requested observed-wall
restriction explicit (score multiplication alone would not guarantee it). 150
structurally feasible trusted candidates are required on active gamma (otherwise fail); support/spacing/finite-PCA
requirements remain. Gamma<1e-6 retains the native selector path exactly.

Particle SC16 displacement loops and forward canonical-offset correction are
removed. Canonical XYZ remains trainable under the native Adam/EMA/M2 flow. The
postcoarse XYZ snapshot is diagnostic only. No new canonical or Macro magnitude
loss is introduced. Gamma<1e-6 returns exact identity and J8 confidence ones, so
K4 row-sum roundoff cannot change sigmoid2's residual-logit path.

## Evidence limits

Native radii are generated before compositing and measure projected footprint/
culling, not alpha occlusion. Changes in outlier metrics are measured, not assumed.
The named-node checks report stored v6.10 confidence as well as new confidence;
the task's claim that every named node previously had confidence1 must be checked
against the saved buffer. Detach only blocks new source-path gradients; shared
NodeMLP, G3 and standard M2 remain coupled. Euclidean trusted KNN can cross folds.
If the fallback runs, selected sources may be below .8; it is recorded explicitly.

Prelaunch sanity uses frozen TRAIN-configured operators on9 evenly spaced TEST
frames per saved checkpoint. It is not a full-TEST benchmark and does not tune
hyperparameters. Existing U8 controllers cannot be retrained/reselected in a
read-only inference test, so only their confidence-scaled displacement is tested.
Fresh training uses confidence-weighted U8 selection and full TEST evaluation.

