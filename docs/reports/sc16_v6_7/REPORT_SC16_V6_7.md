# SC16_v6_7 — fresh seed0

100 completed coarse Adam updates (canonical moments preserved, installed v5 handoff) followed by30000 fine Adam updates. Fine checkpoint30000 = global label30100;30100 total actual Adam updates. Fixed Gaussian count and one training protocol. Full TEST:200 transverse,36 sigmoid2.


## sigmoid2

| Metric | Measured | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 29.266947 | >= 29.22 | True |
| Fold_RGB_PSNR | 30.558731 | >= 30.57 | False |
| LPIPS_A | 0.366862 | <= 0.348 | False |

Step100 r_100=764.469970703125, gamma_auto=2.9279137425640126e-12.
Native TRAIN boundary scan: {'TRAIN_only': True, 'iteration': 10000, 'definition': 'native v5_refine:low-count15% union radial-outer15%, stable particle-ID ties', 'boundary_count': 108096, 'low_count_15_count': 54675, 'radial_outer_15_count': 54675, 'admitted_count': 52802, 'blind_locked_count': 55294, 'lock_definition': 'inside boundary:low_count_15 OR vis_count<3', 'truly_blind_count': 55294, 'vis_count_min': 0, 'vis_count_max': 252, 'inside_observed_factor': 0.18, 'inside_blind_factor': 0.0, 'outside_factor': 1.0, 'actual_zero_factor_count': 55294, 'factor_min': 0.0, 'factor_max': 1.0, 'gamma_auto': 2.9279137425640126e-12}. Count/radial quantiles select the boundary even when all particles have nonzero frustum counts.

## transverse

| Metric | Measured | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 34.593518 | >= 34.5 | True |
| Fold_RGB_PSNR | 29.709284 | >= 29.26 | True |
| CH | 0.851887 | <= 0.065 | False |
| HD95 | 2.299794 | <= 0.568 | False |
| HD95_pred_to_GT | 2.299794 | <= 0.22 | False |
| HD95_GT_to_pred | 0.474178 | <= 0.54 | True |
| CH_GT_to_pred | 0.036246 | <= 0.049 | True |
| Depth_MSE_raw | 0.027698 | <= 0.025 | False |
| Depth_MSE_normalized | 0.000348 | <= 0.00031 | False |

Step100 r_100=0.14806708693504333, gamma_auto=0.9995195751837129.
Native TRAIN boundary scan: {'TRAIN_only': True, 'iteration': 10000, 'definition': 'native v5_refine:low-count15% union radial-outer15%, stable particle-ID ties', 'boundary_count': 56783, 'low_count_15_count': 30000, 'radial_outer_15_count': 30000, 'admitted_count': 24575, 'blind_locked_count': 32208, 'lock_definition': 'inside boundary:low_count_15 OR vis_count<3', 'truly_blind_count': 32142, 'vis_count_min': 0, 'vis_count_max': 200, 'inside_observed_factor': 0.18, 'inside_blind_factor': 0.0, 'outside_factor': 1.0, 'actual_zero_factor_count': 32208, 'factor_min': 0.0, 'factor_max': 1.0, 'gamma_auto': 0.9995195751837129}. Count/radial quantiles select the boundary even when all particles have nonzero frustum counts.

## Full metrics

| scene | TRAIN_PSNR | TEST_PSNR | TRAIN_TEST_PSNR_gap | Fold_RGB_PSNR | SSIM | LPIPS_A | LPIPS_V | Depth_MSE_raw | Depth_MSE_normalized | Fold_Depth_RMSE | Fold_Depth_RMSE_normalized | Prior_Depth_MSE_raw | Prior_Fold_Depth_RMSE | CH | CH_pred_to_GT | CH_GT_to_pred | HD95 | HD95_pred_to_GT | HD95_GT_to_pred | FPS | CUDA_FPS | peak_VRAM_MiB | training_wall_seconds | gamma_auto | boundary_count | low_count_15_count | blind_locked_count | truly_blind_count | admitted_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transverse | 42.58278537750244 | 34.59351842880249 | 7.9892669486999495 | 29.709284086227417 | 0.9517004212737084 | 0.23841995373368263 | 0.3629519760608673 | 0.027698467422742398 | 0.00034766976328683087 | 0.35142458088696005 | 0.03924419721588492 | — | — | 0.8518870346887742 | 0.8156414752633399 | 0.036245559425434386 | 2.2997941068029246 | 2.2997941068029246 | 0.4741782458998295 | 95.40099953282336 | 95.62526509265518 | 1372.30419921875 | 3258.156238538999 | 0.9995195751837129 | 56783 | 30000 | 32208 | 32142 | 24575 |
| sigmoid2 | 29.69083978259374 | 29.26694652769301 | 0.42389325490073304 | 30.558730761210125 | 0.7554238819413714 | 0.3668624990516239 | 0.39952555671334267 | — | 0.008839250354665436 | — | 0.15261689407957924 | 16930.306769476996 | 221.43875461154514 | — | — | — | — | — | — | 66.1889664265373 | 66.28019099265131 | 1742.974609375 | 4873.066026786983 | 2.9279137425640126e-12 | 108096 | 54675 | 55294 | 55294 | 52802 |

Raw depth/CH/HD95 use native dataset coordinates, not verified millimetres. C3VD depth is a monocular prior: raw prior error is separately named in JSON. Fold masks: fixed top10% GT/prior depth-gradient pixels; no TEST data used for training. FPS covers all TEST cameras; VRAM is training PyTorch peak allocated.

v6.7 uses 2000 geometry / 2000 appearance nodes. Initial K4 remains frozen through fine5000; SC16 and G3 use K4 overlap. After fine5000, native J8 adds four G3-routed supports with native prior mass ramp5000..6000 and KL.01. Appearance and U8 parent scoring retain the native base K4. The zero-initialized10-channel node gate precedes the retained G3 translation decoder. Existing Adam moments are preserved.

Boundary at10k: stable bottom15% count union outer15% radius. Inside that union, low-count membership OR count<3 is locked0; remaining members get.18; outside1. Low-count and radial masks are checkpointed. Truly unseen count and locked count are reported separately. This explicit low-quantile lock is stronger than the inspected v6.2 code, which gates on count<3.

Depth,EMA,RGB,sampler andtop32 attenuation follow v6.6: normalized-depth times1-gamma; raw.20 fromFine1 with400-step reset recovery,cosine to.30 by11500; tail.04 andflatness.0005 ramp thenhold; pureEMA.005. Sampler usesv5 through10k thengamma routing. Full v5 RGB schedule andfoldRGB L1.05gamma. No TEST supervision.

Source audit: v6.4 also repaired K4 at2k; v6.7 follows the new explicit frozen-K4 rule and does not perform that repair. Native J8 selection/prior/skinning equations are reused unchanged. Cross-version scores are observations, not controlled proof of causation; CH components from different models cannot guarantee their sum in a new model. See source docs/v6_7_audit.md. RGB pass criteria retain earlier transverse34.50/29.26 andsigmoid2 29.22/30.57/.348 goals; its measuredv6.6 values are included below.


## Measured comparisons (v6.7 minus baseline)

| Scene | Baseline | Metric | Baseline value | v6.7 | Delta |
|---|---|---|---:|---:|---:|
| transverse | v6 | TRAIN_PSNR | 42.953495 | 42.582785 | -0.370709 |
| transverse | v6 | TEST_PSNR | 31.570733 | 34.593518 | +3.022785 |
| transverse | v6 | Fold_RGB_PSNR | 27.012684 | 29.709284 | +2.696600 |
| transverse | v6 | LPIPS_A | 0.237538 | 0.238420 | +0.000882 |
| transverse | v6 | Depth_MSE_raw | 0.145635 | 0.027698 | -0.117937 |
| transverse | v6 | Depth_MSE_normalized | 0.001224 | 0.000348 | -0.000876 |
| transverse | v6 | CH | 0.786651 | 0.851887 | +0.065236 |
| transverse | v6 | CH_pred_to_GT | 0.734935 | 0.815641 | +0.080706 |
| transverse | v6 | CH_GT_to_pred | 0.051716 | 0.036246 | -0.015470 |
| transverse | v6 | HD95 | 2.198941 | 2.299794 | +0.100854 |
| transverse | v6 | HD95_pred_to_GT | 2.198941 | 2.299794 | +0.100854 |
| transverse | v6 | HD95_GT_to_pred | 0.547560 | 0.474178 | -0.073382 |
| transverse | v6 | peak_VRAM_MiB | 1605.325684 | 1372.304199 | -233.021484 |
| transverse | v6.4 J8 | TRAIN_PSNR | 42.452299 | 42.582785 | +0.130487 |
| transverse | v6.4 J8 | TEST_PSNR | 34.639143 | 34.593518 | -0.045625 |
| transverse | v6.4 J8 | TRAIN_TEST_PSNR_gap | 7.813155 | 7.989267 | +0.176112 |
| transverse | v6.4 J8 | Fold_RGB_PSNR | 29.626701 | 29.709284 | +0.082583 |
| transverse | v6.4 J8 | LPIPS_A | 0.247252 | 0.238420 | -0.008832 |
| transverse | v6.4 J8 | Depth_MSE_raw | 0.026432 | 0.027698 | +0.001266 |
| transverse | v6.4 J8 | Depth_MSE_normalized | 0.000616 | 0.000348 | -0.000268 |
| transverse | v6.4 J8 | CH | 0.373947 | 0.851887 | +0.477940 |
| transverse | v6.4 J8 | CH_pred_to_GT | 0.324437 | 0.815641 | +0.491205 |
| transverse | v6.4 J8 | CH_GT_to_pred | 0.049511 | 0.036246 | -0.013265 |
| transverse | v6.4 J8 | HD95 | 1.460937 | 2.299794 | +0.838857 |
| transverse | v6.4 J8 | HD95_pred_to_GT | 1.460937 | 2.299794 | +0.838857 |
| transverse | v6.4 J8 | HD95_GT_to_pred | 0.539095 | 0.474178 | -0.064917 |
| transverse | v6.4 J8 | peak_VRAM_MiB | 1377.883789 | 1372.304199 | -5.579590 |
| transverse | v6.4 J8 | boundary_count | 56727.000000 | 56783.000000 | +56.000000 |
| transverse | v6.4 J8 | blind_locked_count | 37222.000000 | 32208.000000 | -5014.000000 |
| transverse | v6.4 J8 | truly_blind_count | 37222.000000 | 32142.000000 | -5080.000000 |
| transverse | v6.4 J8 | admitted_count | 19505.000000 | 24575.000000 | +5070.000000 |
| transverse | v6.4 K4 learned | TRAIN_PSNR | 42.275048 | 42.582785 | +0.307738 |
| transverse | v6.4 K4 learned | TEST_PSNR | 32.996587 | 34.593518 | +1.596932 |
| transverse | v6.4 K4 learned | TRAIN_TEST_PSNR_gap | 9.278461 | 7.989267 | -1.289194 |
| transverse | v6.4 K4 learned | Fold_RGB_PSNR | 27.396187 | 29.709284 | +2.313097 |
| transverse | v6.4 K4 learned | LPIPS_A | 0.261463 | 0.238420 | -0.023043 |
| transverse | v6.4 K4 learned | Depth_MSE_raw | 0.055619 | 0.027698 | -0.027921 |
| transverse | v6.4 K4 learned | Depth_MSE_normalized | 0.000692 | 0.000348 | -0.000344 |
| transverse | v6.4 K4 learned | CH | 0.302922 | 0.851887 | +0.548965 |
| transverse | v6.4 K4 learned | CH_pred_to_GT | 0.272569 | 0.815641 | +0.543072 |
| transverse | v6.4 K4 learned | CH_GT_to_pred | 0.030352 | 0.036246 | +0.005893 |
| transverse | v6.4 K4 learned | HD95 | 1.239634 | 2.299794 | +1.060160 |
| transverse | v6.4 K4 learned | HD95_pred_to_GT | 1.239634 | 2.299794 | +1.060160 |
| transverse | v6.4 K4 learned | HD95_GT_to_pred | 0.422029 | 0.474178 | +0.052149 |
| transverse | v6.4 K4 learned | peak_VRAM_MiB | 1284.352051 | 1372.304199 | +87.952148 |
| transverse | v6.4 K4 learned | boundary_count | 50516.000000 | 56783.000000 | +6267.000000 |
| transverse | v6.4 K4 learned | blind_locked_count | 50052.000000 | 32208.000000 | -17844.000000 |
| transverse | v6.4 K4 learned | truly_blind_count | 50052.000000 | 32142.000000 | -17910.000000 |
| transverse | v6.4 K4 learned | admitted_count | 464.000000 | 24575.000000 | +24111.000000 |
| transverse | v6.5 K8 | TRAIN_PSNR | 41.003039 | 42.582785 | +1.579746 |
| transverse | v6.5 K8 | TEST_PSNR | 34.253152 | 34.593518 | +0.340366 |
| transverse | v6.5 K8 | TRAIN_TEST_PSNR_gap | 6.749886 | 7.989267 | +1.239380 |
| transverse | v6.5 K8 | Fold_RGB_PSNR | 29.095278 | 29.709284 | +0.614006 |
| transverse | v6.5 K8 | LPIPS_A | 0.280383 | 0.238420 | -0.041963 |
| transverse | v6.5 K8 | Depth_MSE_raw | 0.050078 | 0.027698 | -0.022379 |
| transverse | v6.5 K8 | Depth_MSE_normalized | 0.004577 | 0.000348 | -0.004230 |
| transverse | v6.5 K8 | CH | 1.968005 | 0.851887 | -1.116118 |
| transverse | v6.5 K8 | CH_pred_to_GT | 1.915628 | 0.815641 | -1.099986 |
| transverse | v6.5 K8 | CH_GT_to_pred | 0.052377 | 0.036246 | -0.016132 |
| transverse | v6.5 K8 | HD95 | 3.394471 | 2.299794 | -1.094677 |
| transverse | v6.5 K8 | HD95_pred_to_GT | 3.394471 | 2.299794 | -1.094677 |
| transverse | v6.5 K8 | HD95_GT_to_pred | 0.541160 | 0.474178 | -0.066981 |
| transverse | v6.5 K8 | peak_VRAM_MiB | 1416.110352 | 1372.304199 | -43.806152 |
| transverse | v6.5 K8 | boundary_count | 57152.000000 | 56783.000000 | -369.000000 |
| transverse | v6.5 K8 | blind_locked_count | 46712.000000 | 32208.000000 | -14504.000000 |
| transverse | v6.5 K8 | truly_blind_count | 46712.000000 | 32142.000000 | -14570.000000 |
| transverse | v6.5 K8 | admitted_count | 10440.000000 | 24575.000000 | +14135.000000 |
| transverse | v6.6 K4+G3 | TRAIN_PSNR | 41.724160 | 42.582785 | +0.858625 |
| transverse | v6.6 K4+G3 | TEST_PSNR | 33.642429 | 34.593518 | +0.951089 |
| transverse | v6.6 K4+G3 | TRAIN_TEST_PSNR_gap | 8.081731 | 7.989267 | -0.092464 |
| transverse | v6.6 K4+G3 | Fold_RGB_PSNR | 28.121242 | 29.709284 | +1.588042 |
| transverse | v6.6 K4+G3 | LPIPS_A | 0.275996 | 0.238420 | -0.037576 |
| transverse | v6.6 K4+G3 | Depth_MSE_raw | 0.060726 | 0.027698 | -0.033028 |
| transverse | v6.6 K4+G3 | Depth_MSE_normalized | 0.000794 | 0.000348 | -0.000447 |
| transverse | v6.6 K4+G3 | CH | 0.809442 | 0.851887 | +0.042445 |
| transverse | v6.6 K4+G3 | CH_pred_to_GT | 0.769790 | 0.815641 | +0.045852 |
| transverse | v6.6 K4+G3 | CH_GT_to_pred | 0.039652 | 0.036246 | -0.003406 |
| transverse | v6.6 K4+G3 | HD95 | 2.051240 | 2.299794 | +0.248555 |
| transverse | v6.6 K4+G3 | HD95_pred_to_GT | 2.051240 | 2.299794 | +0.248555 |
| transverse | v6.6 K4+G3 | HD95_GT_to_pred | 0.496729 | 0.474178 | -0.022551 |
| transverse | v6.6 K4+G3 | peak_VRAM_MiB | 1280.499023 | 1372.304199 | +91.805176 |
| transverse | v6.6 K4+G3 | boundary_count | 50114.000000 | 56783.000000 | +6669.000000 |
| transverse | v6.6 K4+G3 | blind_locked_count | 49405.000000 | 32208.000000 | -17197.000000 |
| transverse | v6.6 K4+G3 | truly_blind_count | 49405.000000 | 32142.000000 | -17263.000000 |
| transverse | v6.6 K4+G3 | admitted_count | 709.000000 | 24575.000000 | +23866.000000 |
| sigmoid2 | v6 | TRAIN_PSNR | 29.502380 | 29.690840 | +0.188459 |
| sigmoid2 | v6 | TEST_PSNR | 29.290271 | 29.266947 | -0.023325 |
| sigmoid2 | v6 | Fold_RGB_PSNR | 30.138282 | 30.558731 | +0.420449 |
| sigmoid2 | v6 | LPIPS_A | 0.389924 | 0.366862 | -0.023061 |
| sigmoid2 | v6 | Depth_MSE_normalized | 0.005833 | 0.008839 | +0.003006 |
| sigmoid2 | v6 | peak_VRAM_MiB | 2773.286621 | 1742.974609 | -1030.312012 |
| sigmoid2 | v6.4 J8 | TRAIN_PSNR | 29.624145 | 29.690840 | +0.066695 |
| sigmoid2 | v6.4 J8 | TEST_PSNR | 29.196771 | 29.266947 | +0.070175 |
| sigmoid2 | v6.4 J8 | TRAIN_TEST_PSNR_gap | 0.427374 | 0.423893 | -0.003480 |
| sigmoid2 | v6.4 J8 | Fold_RGB_PSNR | 30.535785 | 30.558731 | +0.022946 |
| sigmoid2 | v6.4 J8 | LPIPS_A | 0.367822 | 0.366862 | -0.000959 |
| sigmoid2 | v6.4 J8 | Depth_MSE_normalized | 0.008766 | 0.008839 | +0.000074 |
| sigmoid2 | v6.4 J8 | peak_VRAM_MiB | 1743.244141 | 1742.974609 | -0.269531 |
| sigmoid2 | v6.4 J8 | boundary_count | 108130.000000 | 108096.000000 | -34.000000 |
| sigmoid2 | v6.4 J8 | blind_locked_count | 55340.000000 | 55294.000000 | -46.000000 |
| sigmoid2 | v6.4 J8 | truly_blind_count | 55340.000000 | 55294.000000 | -46.000000 |
| sigmoid2 | v6.4 J8 | admitted_count | 52790.000000 | 52802.000000 | +12.000000 |
| sigmoid2 | v6.4 K4 learned | TRAIN_PSNR | 29.495843 | 29.690840 | +0.194997 |
| sigmoid2 | v6.4 K4 learned | TEST_PSNR | 29.092074 | 29.266947 | +0.174872 |
| sigmoid2 | v6.4 K4 learned | TRAIN_TEST_PSNR_gap | 0.403769 | 0.423893 | +0.020125 |
| sigmoid2 | v6.4 K4 learned | Fold_RGB_PSNR | 30.388805 | 30.558731 | +0.169925 |
| sigmoid2 | v6.4 K4 learned | LPIPS_A | 0.376812 | 0.366862 | -0.009949 |
| sigmoid2 | v6.4 K4 learned | Depth_MSE_normalized | 0.008825 | 0.008839 | +0.000014 |
| sigmoid2 | v6.4 K4 learned | peak_VRAM_MiB | 1585.736328 | 1742.974609 | +157.238281 |
| sigmoid2 | v6.4 K4 learned | boundary_count | 108160.000000 | 108096.000000 | -64.000000 |
| sigmoid2 | v6.4 K4 learned | blind_locked_count | 55372.000000 | 55294.000000 | -78.000000 |
| sigmoid2 | v6.4 K4 learned | truly_blind_count | 55372.000000 | 55294.000000 | -78.000000 |
| sigmoid2 | v6.4 K4 learned | admitted_count | 52788.000000 | 52802.000000 | +14.000000 |
| sigmoid2 | v6.5 K8 | TRAIN_PSNR | 29.555045 | 29.690840 | +0.135795 |
| sigmoid2 | v6.5 K8 | TEST_PSNR | 29.108597 | 29.266947 | +0.158350 |
| sigmoid2 | v6.5 K8 | TRAIN_TEST_PSNR_gap | 0.446448 | 0.423893 | -0.022555 |
| sigmoid2 | v6.5 K8 | Fold_RGB_PSNR | 30.513336 | 30.558731 | +0.045394 |
| sigmoid2 | v6.5 K8 | LPIPS_A | 0.374379 | 0.366862 | -0.007516 |
| sigmoid2 | v6.5 K8 | Depth_MSE_normalized | 0.009101 | 0.008839 | -0.000262 |
| sigmoid2 | v6.5 K8 | peak_VRAM_MiB | 1822.594727 | 1742.974609 | -79.620117 |
| sigmoid2 | v6.5 K8 | boundary_count | 108146.000000 | 108096.000000 | -50.000000 |
| sigmoid2 | v6.5 K8 | blind_locked_count | 55239.000000 | 55294.000000 | +55.000000 |
| sigmoid2 | v6.5 K8 | truly_blind_count | 55239.000000 | 55294.000000 | +55.000000 |
| sigmoid2 | v6.5 K8 | admitted_count | 52907.000000 | 52802.000000 | -105.000000 |
| sigmoid2 | v6.6 K4+G3 | TRAIN_PSNR | 29.790588 | 29.690840 | -0.099748 |
| sigmoid2 | v6.6 K4+G3 | TEST_PSNR | 29.285537 | 29.266947 | -0.018591 |
| sigmoid2 | v6.6 K4+G3 | TRAIN_TEST_PSNR_gap | 0.505050 | 0.423893 | -0.081157 |
| sigmoid2 | v6.6 K4+G3 | Fold_RGB_PSNR | 30.494531 | 30.558731 | +0.064200 |
| sigmoid2 | v6.6 K4+G3 | LPIPS_A | 0.364409 | 0.366862 | +0.002454 |
| sigmoid2 | v6.6 K4+G3 | Depth_MSE_normalized | 0.010206 | 0.008839 | -0.001367 |
| sigmoid2 | v6.6 K4+G3 | peak_VRAM_MiB | 1585.571777 | 1742.974609 | +157.402832 |
| sigmoid2 | v6.6 K4+G3 | boundary_count | 107689.000000 | 108096.000000 | +407.000000 |
| sigmoid2 | v6.6 K4+G3 | blind_locked_count | 54872.000000 | 55294.000000 | +422.000000 |
| sigmoid2 | v6.6 K4+G3 | truly_blind_count | 54872.000000 | 55294.000000 | +422.000000 |
| sigmoid2 | v6.6 K4+G3 | admitted_count | 52817.000000 | 52802.000000 | -15.000000 |
