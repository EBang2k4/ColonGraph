# SC16_v6_4 — fresh seed0

100 native coarse forward/backward (99 Adam + gradient handoff) followed by30000 fine Adam updates. Fine checkpoint30000 = global label30100;30099 total actual Adam updates. Fixed Gaussian count and one training protocol. Full TEST:200 transverse,36 sigmoid2.


## sigmoid2

| Metric | Measured | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 29.196771 | >= 29.22 | False |
| Fold_RGB_PSNR | 30.535785 | >= 30.57 | False |
| LPIPS_A | 0.367822 | <= 0.347 | False |

Step100 r_100=764.470703125, gamma_auto=2.927902521911697e-12.
Native TRAIN boundary scan: {'TRAIN_only': True, 'iteration': 10000, 'definition': 'native v5_refine:low-count15% union radial-outer15%, stable particle-ID ties', 'boundary_count': 108130, 'admitted_count': 52790, 'truly_blind_count': 55340, 'vis_count_min': 0, 'vis_count_max': 252, 'inside_observed_factor': 0.1500000000001464, 'inside_blind_factor': 0.0, 'outside_factor': 1.0, 'actual_zero_factor_count': 55340, 'factor_min': 0.0, 'factor_max': 1.0, 'gamma_auto': 2.927902521911697e-12}. Count/radial quantiles select the boundary even when all particles have nonzero frustum counts.

## transverse

| Metric | Measured | Target | Pass |
|---|---:|---:|---|
| TEST_PSNR | 34.639143 | >= 34.5 | True |
| Fold_RGB_PSNR | 29.626701 | >= 29.26 | True |
| CH | 0.373947 | <= 0.065 | False |
| HD95 | 1.460937 | <= 0.575 | False |
| HD95_pred_to_GT | 1.460937 | <= 0.22 | False |
| HD95_GT_to_pred | 0.539095 | <= 0.568 | True |

Step100 r_100=0.1482958197593689, gamma_auto=0.9995166011108223.
Native TRAIN boundary scan: {'TRAIN_only': True, 'iteration': 10000, 'definition': 'native v5_refine:low-count15% union radial-outer15%, stable particle-ID ties', 'boundary_count': 56727, 'admitted_count': 19505, 'truly_blind_count': 37222, 'vis_count_min': 0, 'vis_count_max': 200, 'inside_observed_factor': 0.19997583005554112, 'inside_blind_factor': 0.0, 'outside_factor': 1.0, 'actual_zero_factor_count': 37222, 'factor_min': 0.0, 'factor_max': 1.0, 'gamma_auto': 0.9995166011108223}. Count/radial quantiles select the boundary even when all particles have nonzero frustum counts.

## Stricter transverse targets from the specification

| Metric | Measured | Target | Pass |
|---|---:|---:|---|
| CH | 0.373947 | <= 0.0645 | False |
| HD95_pred_to_GT | 1.460937 | <= 0.218 | False |
| HD95 | 1.460937 | <= 0.568 | False |

## Full metrics

| scene | TRAIN_PSNR | TEST_PSNR | TRAIN_TEST_PSNR_gap | Fold_RGB_PSNR | SSIM | LPIPS_A | LPIPS_V | Depth_MSE_raw | Depth_MSE_normalized | Fold_Depth_RMSE | CH | HD95 | HD95_pred_to_GT | HD95_GT_to_pred | FPS | CUDA_FPS | peak_VRAM_MiB | training_wall_seconds | gamma_auto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transverse | 42.45229871749878 | 34.63914338111877 | 7.813155336380007 | 29.626701011657715 | 0.9529306972026825 | 0.24725157245993615 | 0.36414121493697166 | 0.02643216706579551 | 0.0006161394941591425 | 0.38435773879289625 | 0.37394733119504336 | 1.4609371027655151 | 1.4609371027655151 | 0.5390950993610059 | 96.31664703501767 | 96.53776349666029 | 1377.8837890625 | 3077.0479070850124 | 0.9995166011108223 |
| sigmoid2 | 29.62414466767084 | 29.19677103890313 | 0.427373628767711 | 30.53578472137451 | 0.755145377582974 | 0.36782168803943527 | 0.4032113750775655 | — | 0.008765745086647157 | — | — | — | — | — | 67.10697716238529 | 67.20046713703633 | 1743.244140625 | 4530.320131035987 | 2.927902521911697e-12 |

Raw depth/CH/HD95 use native dataset coordinates, not verified millimetres. C3VD depth is a monocular prior: raw prior error is separately named in JSON. Fold masks: fixed top10% GT/prior depth-gradient pixels; no TEST data used for training. FPS covers all TEST cameras; VRAM is training PyTorch peak allocated.

v6.4:2000 geometry/2000 appearance nodes; top32 gate; blind boundary factor0 and observed factor.15(1-gamma)+.20gamma applied once. Early raw.20 from101 with cosine off2500..2800; reset window off through10k; cosine late raw.30/tail.05 held through30k,flat.0005 released20k..26k. No depth-gradient loss. Exact v5 RGB schedule (final MSE10),fold RGB L1.05gamma. Route to exact v5 sampler with probability1-gamma or uniform shuffled queue with probabilitygamma. One soft EMA sync of weight.50gamma after restore10k.

Native coarse is100 forward/backward with99 Adam steps plus gradient handoff, as in prior v6 runs. Targets are measured checks, not causal guarantees. v5 residual sampler already includes50% uniform; selecting that sampler with probability1 does not mean100% pure residual weighting. v6.2 mask counts did not imply actual freezing on sigmoid2.


## Measured comparisons (v6.4 minus baseline)

| Scene | Baseline | Metric | Baseline value | v6.4 | Delta |
|---|---|---|---:|---:|---:|
| transverse | v6 | TRAIN_PSNR | 42.953495 | 42.452299 | -0.501196 |
| transverse | v6 | TEST_PSNR | 31.570733 | 34.639143 | +3.068410 |
| transverse | v6 | Fold_RGB_PSNR | 27.012684 | 29.626701 | +2.614017 |
| transverse | v6 | LPIPS_A | 0.237538 | 0.247252 | +0.009714 |
| transverse | v6 | CH | 0.786651 | 0.373947 | -0.412704 |
| transverse | v6 | HD95 | 2.198941 | 1.460937 | -0.738003 |
| transverse | v6 | HD95_pred_to_GT | 2.198941 | 1.460937 | -0.738003 |
| transverse | v6 | HD95_GT_to_pred | 0.547560 | 0.539095 | -0.008465 |
| transverse | v6 | peak_VRAM_MiB | 1605.325684 | 1377.883789 | -227.441895 |
| transverse | v6.2 | TRAIN_PSNR | 43.079855 | 42.452299 | -0.627556 |
| transverse | v6.2 | TEST_PSNR | 34.292612 | 34.639143 | +0.346532 |
| transverse | v6.2 | Fold_RGB_PSNR | 28.952609 | 29.626701 | +0.674092 |
| transverse | v6.2 | LPIPS_A | 0.208222 | 0.247252 | +0.039029 |
| transverse | v6.2 | CH | 0.070231 | 0.373947 | +0.303716 |
| transverse | v6.2 | HD95 | 0.611320 | 1.460937 | +0.849617 |
| transverse | v6.2 | HD95_pred_to_GT | 0.225096 | 1.460937 | +1.235841 |
| transverse | v6.2 | HD95_GT_to_pred | 0.611320 | 0.539095 | -0.072225 |
| transverse | v6.2 | peak_VRAM_MiB | 1400.473145 | 1377.883789 | -22.589355 |
| transverse | v6.3 | TRAIN_PSNR | 42.924808 | 42.452299 | -0.472509 |
| transverse | v6.3 | TEST_PSNR | 34.042326 | 34.639143 | +0.596817 |
| transverse | v6.3 | TRAIN_TEST_PSNR_gap | 8.882481 | 7.813155 | -1.069326 |
| transverse | v6.3 | Fold_RGB_PSNR | 28.793175 | 29.626701 | +0.833526 |
| transverse | v6.3 | LPIPS_A | 0.227577 | 0.247252 | +0.019675 |
| transverse | v6.3 | CH | 0.073277 | 0.373947 | +0.300670 |
| transverse | v6.3 | HD95 | 0.567799 | 1.460937 | +0.893139 |
| transverse | v6.3 | HD95_pred_to_GT | 0.303325 | 1.460937 | +1.157612 |
| transverse | v6.3 | HD95_GT_to_pred | 0.567799 | 0.539095 | -0.028703 |
| transverse | v6.3 | peak_VRAM_MiB | 1099.738770 | 1377.883789 | +278.145020 |
| sigmoid2 | v6 | TRAIN_PSNR | 29.502380 | 29.624145 | +0.121764 |
| sigmoid2 | v6 | TEST_PSNR | 29.290271 | 29.196771 | -0.093500 |
| sigmoid2 | v6 | Fold_RGB_PSNR | 30.138282 | 30.535785 | +0.397503 |
| sigmoid2 | v6 | LPIPS_A | 0.389924 | 0.367822 | -0.022102 |
| sigmoid2 | v6 | peak_VRAM_MiB | 2773.286621 | 1743.244141 | -1030.042480 |
| sigmoid2 | v6.2 | TRAIN_PSNR | 29.641070 | 29.624145 | -0.016926 |
| sigmoid2 | v6.2 | TEST_PSNR | 29.217252 | 29.196771 | -0.020481 |
| sigmoid2 | v6.2 | Fold_RGB_PSNR | 30.458316 | 30.535785 | +0.077469 |
| sigmoid2 | v6.2 | LPIPS_A | 0.368693 | 0.367822 | -0.000872 |
| sigmoid2 | v6.2 | peak_VRAM_MiB | 1761.075684 | 1743.244141 | -17.831543 |
| sigmoid2 | v6.3 | TRAIN_PSNR | 29.593827 | 29.624145 | +0.030318 |
| sigmoid2 | v6.3 | TEST_PSNR | 29.133106 | 29.196771 | +0.063665 |
| sigmoid2 | v6.3 | TRAIN_TEST_PSNR_gap | 0.460721 | 0.427374 | -0.033348 |
| sigmoid2 | v6.3 | Fold_RGB_PSNR | 30.482252 | 30.535785 | +0.053533 |
| sigmoid2 | v6.3 | LPIPS_A | 0.367124 | 0.367822 | +0.000698 |
| sigmoid2 | v6.3 | peak_VRAM_MiB | 1763.948730 | 1743.244141 | -20.704590 |
