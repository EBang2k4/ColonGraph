# SC16_v6_clean_plus — fresh seed0

100 completed coarse Adam updates +30000 fine updates. Miniconda, two GPUs, one gamma-controlled protocol. All final metrics use full TEST; TRAIN PSNR uses all TRAIN.

| Metric | transverse | sigmoid2 |
|---|---:|---:|
| TRAIN_PSNR | 43.11113182067871 | 29.691406302981907 |
| TEST_PSNR | 34.318835248947146 | 29.254180060492622 |
| TRAIN_TEST_PSNR_gap | 8.792296571731562 | 0.43722624248928454 |
| Fold_RGB_PSNR | 29.00284399032593 | 30.781327936384415 |
| SSIM | 0.9537797990441322 | 0.7583573576476839 |
| LPIPS_A | 0.20941245175898074 | 0.35360848075813717 |
| LPIPS_V | 0.33660305470228197 | 0.39763849932286477 |
| Depth_MSE_raw | 0.02117294828989543 | 15883.318366156684 |
| Depth_MSE_normalized | 0.0002664075980283087 | 0.008780128173788803 |
| Fold_Depth_RMSE | 0.35312583945691584 | 215.45648362901477 |
| Fold_Depth_RMSE_normalized | 0.0393931429181248 | 0.15487296558502647 |
| CH | 0.06932070472443823 | N/A |
| CH_pred_to_GT | 0.017141955699585126 | N/A |
| CH_GT_to_pred | 0.052178749024853095 | N/A |
| HD95 | 0.5854743238974175 | N/A |
| HD95_pred_to_GT | 0.24910329715869906 | N/A |
| HD95_GT_to_pred | 0.5854743238974175 | N/A |
| FPS | 93.10643958006563 | 44.11769565907654 |
| CUDA_FPS | 93.31625126878652 | 45.41674793929977 |
| peak_VRAM_MiB | 1383.56689453125 | 1747.287109375 |
| inference_peak_VRAM_MiB | 614.60595703125 | 863.62158203125 |
| training_wall_seconds | 3727.02038502699 | 5391.338583945995 |
| gamma_auto | 0.999519562618903 | 2.9279137425640126e-12 |
| depth_modality | metric GT in native dataset coordinates | estimated prior; raw prior error is not metric GT |

C3VD raw/fold depth columns measure an estimated prior; geometry CH/HD95 are unavailable there. Physical mm conversion is not verified. FPS and CUDA_FPS measure render only; peak_VRAM_MiB is training PyTorch peak allocation.

## Requested transverse geometry targets

| Metric | Measured | Target | Pass |
|---|---:|---:|---|
| CH | 0.069321 | <= 0.068 | False |
| CH_pred_to_GT | 0.017142 | <= 0.014 | False |
| CH_GT_to_pred | 0.052179 | <= 0.044 | False |
| HD95 | 0.585474 | <= 0.55 | False |
| HD95_pred_to_GT | 0.249103 | <= 0.23 | False |
| Depth_MSE_raw | 0.021173 | <= 0.025 | True |

## TEST / Fold RGB change against clean_unified

| Scene | Metric | Baseline | Current | Improved |
|---|---|---:|---:|---|
| transverse | TEST_PSNR | 34.249363 | 34.318835 | True |
| transverse | Fold_RGB_PSNR | 28.898395 | 29.002844 | True |
| sigmoid2 | TEST_PSNR | 29.193160 | 29.254180 | True |
| sigmoid2 | Fold_RGB_PSNR | 30.492362 | 30.781328 | True |

## Historical comparisons

| Scene | Version | Metric | Prior | Clean plus | Delta | Provenance |
|---|---|---|---:|---:|---:|---|
| transverse | clean_unified | TRAIN_PSNR | 42.985557 | 43.111132 | +0.125575 | measured historical full-run report |
| transverse | clean_unified | TEST_PSNR | 34.249363 | 34.318835 | +0.069472 | measured historical full-run report |
| transverse | clean_unified | TRAIN_TEST_PSNR_gap | 8.736193 | 8.792297 | +0.056103 | measured historical full-run report |
| transverse | clean_unified | Fold_RGB_PSNR | 28.898395 | 29.002844 | +0.104449 | measured historical full-run report |
| transverse | clean_unified | SSIM | 0.953619 | 0.953780 | +0.000161 | measured historical full-run report |
| transverse | clean_unified | LPIPS_A | 0.215589 | 0.209412 | -0.006177 | measured historical full-run report |
| transverse | clean_unified | LPIPS_V | 0.342513 | 0.336603 | -0.005910 | measured historical full-run report |
| transverse | clean_unified | Depth_MSE_raw | 0.023067 | 0.021173 | -0.001894 | measured historical full-run report |
| transverse | clean_unified | Depth_MSE_normalized | 0.000291 | 0.000266 | -0.000025 | measured historical full-run report |
| transverse | clean_unified | Fold_Depth_RMSE | 0.351781 | 0.353126 | +0.001345 | measured historical full-run report |
| transverse | clean_unified | Fold_Depth_RMSE_normalized | 0.039407 | 0.039393 | -0.000014 | measured historical full-run report |
| transverse | clean_unified | CH | 0.077087 | 0.069321 | -0.007766 | measured historical full-run report |
| transverse | clean_unified | CH_pred_to_GT | 0.026131 | 0.017142 | -0.008989 | measured historical full-run report |
| transverse | clean_unified | CH_GT_to_pred | 0.050956 | 0.052179 | +0.001222 | measured historical full-run report |
| transverse | clean_unified | HD95 | 0.569953 | 0.585474 | +0.015521 | measured historical full-run report |
| transverse | clean_unified | HD95_pred_to_GT | 0.296464 | 0.249103 | -0.047361 | measured historical full-run report |
| transverse | clean_unified | HD95_GT_to_pred | 0.569953 | 0.585474 | +0.015521 | measured historical full-run report |
| transverse | clean_unified | FPS | 93.422791 | 93.106440 | -0.316351 | measured historical full-run report |
| transverse | clean_unified | CUDA_FPS | 93.637740 | 93.316251 | -0.321489 | measured historical full-run report |
| transverse | clean_unified | peak_VRAM_MiB | 1386.147949 | 1383.566895 | -2.581055 | measured historical full-run report |
| transverse | clean_unified | inference_peak_VRAM_MiB | 613.236816 | 614.605957 | +1.369141 | measured historical full-run report |
| transverse | clean_unified | training_wall_seconds | 3939.505052 | 3727.020385 | -212.484667 | measured historical full-run report |
| transverse | v6.4 J8 | TRAIN_PSNR | 42.452299 | 43.111132 | +0.658833 | measured historical full-run report |
| transverse | v6.4 J8 | TEST_PSNR | 34.639143 | 34.318835 | -0.320308 | measured historical full-run report |
| transverse | v6.4 J8 | TRAIN_TEST_PSNR_gap | 7.813155 | 8.792297 | +0.979141 | measured historical full-run report |
| transverse | v6.4 J8 | Fold_RGB_PSNR | 29.626701 | 29.002844 | -0.623857 | measured historical full-run report |
| transverse | v6.4 J8 | SSIM | 0.952931 | 0.953780 | +0.000849 | measured historical full-run report |
| transverse | v6.4 J8 | LPIPS_A | 0.247252 | 0.209412 | -0.037839 | measured historical full-run report |
| transverse | v6.4 J8 | LPIPS_V | 0.364141 | 0.336603 | -0.027538 | measured historical full-run report |
| transverse | v6.4 J8 | Depth_MSE_raw | 0.026432 | 0.021173 | -0.005259 | measured historical full-run report |
| transverse | v6.4 J8 | Depth_MSE_normalized | 0.000616 | 0.000266 | -0.000350 | measured historical full-run report |
| transverse | v6.4 J8 | Fold_Depth_RMSE | 0.384358 | 0.353126 | -0.031232 | measured historical full-run report |
| transverse | v6.4 J8 | Fold_Depth_RMSE_normalized | 0.045204 | 0.039393 | -0.005811 | measured historical full-run report |
| transverse | v6.4 J8 | CH | 0.373947 | 0.069321 | -0.304627 | measured historical full-run report |
| transverse | v6.4 J8 | CH_pred_to_GT | 0.324437 | 0.017142 | -0.307295 | measured historical full-run report |
| transverse | v6.4 J8 | CH_GT_to_pred | 0.049511 | 0.052179 | +0.002668 | measured historical full-run report |
| transverse | v6.4 J8 | HD95 | 1.460937 | 0.585474 | -0.875463 | measured historical full-run report |
| transverse | v6.4 J8 | HD95_pred_to_GT | 1.460937 | 0.249103 | -1.211834 | measured historical full-run report |
| transverse | v6.4 J8 | HD95_GT_to_pred | 0.539095 | 0.585474 | +0.046379 | measured historical full-run report |
| transverse | v6.4 J8 | FPS | 96.316647 | 93.106440 | -3.210207 | measured historical full-run report |
| transverse | v6.4 J8 | CUDA_FPS | 96.537763 | 93.316251 | -3.221512 | measured historical full-run report |
| transverse | v6.4 J8 | peak_VRAM_MiB | 1377.883789 | 1383.566895 | +5.683105 | measured historical full-run report |
| transverse | v6.4 J8 | training_wall_seconds | 3077.047907 | 3727.020385 | +649.972478 | measured historical full-run report |
| transverse | v6.7 | TRAIN_PSNR | 42.582785 | 43.111132 | +0.528346 | measured historical full-run report |
| transverse | v6.7 | TEST_PSNR | 34.593518 | 34.318835 | -0.274683 | measured historical full-run report |
| transverse | v6.7 | TRAIN_TEST_PSNR_gap | 7.989267 | 8.792297 | +0.803030 | measured historical full-run report |
| transverse | v6.7 | Fold_RGB_PSNR | 29.709284 | 29.002844 | -0.706440 | measured historical full-run report |
| transverse | v6.7 | SSIM | 0.951700 | 0.953780 | +0.002079 | measured historical full-run report |
| transverse | v6.7 | LPIPS_A | 0.238420 | 0.209412 | -0.029008 | measured historical full-run report |
| transverse | v6.7 | LPIPS_V | 0.362952 | 0.336603 | -0.026349 | measured historical full-run report |
| transverse | v6.7 | Depth_MSE_raw | 0.027698 | 0.021173 | -0.006526 | measured historical full-run report |
| transverse | v6.7 | Depth_MSE_normalized | 0.000348 | 0.000266 | -0.000081 | measured historical full-run report |
| transverse | v6.7 | Fold_Depth_RMSE | 0.351425 | 0.353126 | +0.001701 | measured historical full-run report |
| transverse | v6.7 | Fold_Depth_RMSE_normalized | 0.039244 | 0.039393 | +0.000149 | measured historical full-run report |
| transverse | v6.7 | CH | 0.851887 | 0.069321 | -0.782566 | measured historical full-run report |
| transverse | v6.7 | CH_pred_to_GT | 0.815641 | 0.017142 | -0.798500 | measured historical full-run report |
| transverse | v6.7 | CH_GT_to_pred | 0.036246 | 0.052179 | +0.015933 | measured historical full-run report |
| transverse | v6.7 | HD95 | 2.299794 | 0.585474 | -1.714320 | measured historical full-run report |
| transverse | v6.7 | HD95_pred_to_GT | 2.299794 | 0.249103 | -2.050691 | measured historical full-run report |
| transverse | v6.7 | HD95_GT_to_pred | 0.474178 | 0.585474 | +0.111296 | measured historical full-run report |
| transverse | v6.7 | FPS | 95.401000 | 93.106440 | -2.294560 | measured historical full-run report |
| transverse | v6.7 | CUDA_FPS | 95.625265 | 93.316251 | -2.309014 | measured historical full-run report |
| transverse | v6.7 | peak_VRAM_MiB | 1372.304199 | 1383.566895 | +11.262695 | measured historical full-run report |
| transverse | v6.7 | training_wall_seconds | 3258.156239 | 3727.020385 | +468.864146 | measured historical full-run report |
| transverse | v6.8 | TRAIN_PSNR | 42.920002 | 43.111132 | +0.191130 | measured historical full-run report |
| transverse | v6.8 | TEST_PSNR | 31.796907 | 34.318835 | +2.521928 | measured historical full-run report |
| transverse | v6.8 | TRAIN_TEST_PSNR_gap | 11.123095 | 8.792297 | -2.330798 | measured historical full-run report |
| transverse | v6.8 | Fold_RGB_PSNR | 27.404999 | 29.002844 | +1.597845 | measured historical full-run report |
| transverse | v6.8 | SSIM | 0.947212 | 0.953780 | +0.006567 | measured historical full-run report |
| transverse | v6.8 | LPIPS_A | 0.229085 | 0.209412 | -0.019673 | measured historical full-run report |
| transverse | v6.8 | LPIPS_V | 0.352239 | 0.336603 | -0.015636 | measured historical full-run report |
| transverse | v6.8 | Depth_MSE_raw | 0.037122 | 0.021173 | -0.015949 | measured historical full-run report |
| transverse | v6.8 | Depth_MSE_normalized | 0.000476 | 0.000266 | -0.000209 | measured historical full-run report |
| transverse | v6.8 | Fold_Depth_RMSE | 0.366437 | 0.353126 | -0.013311 | measured historical full-run report |
| transverse | v6.8 | Fold_Depth_RMSE_normalized | 0.041189 | 0.039393 | -0.001796 | measured historical full-run report |
| transverse | v6.8 | CH | 0.097868 | 0.069321 | -0.028547 | measured historical full-run report |
| transverse | v6.8 | CH_pred_to_GT | 0.031518 | 0.017142 | -0.014376 | measured historical full-run report |
| transverse | v6.8 | CH_GT_to_pred | 0.066349 | 0.052179 | -0.014171 | measured historical full-run report |
| transverse | v6.8 | HD95 | 0.661733 | 0.585474 | -0.076259 | measured historical full-run report |
| transverse | v6.8 | HD95_pred_to_GT | 0.369010 | 0.249103 | -0.119906 | measured historical full-run report |
| transverse | v6.8 | HD95_GT_to_pred | 0.661733 | 0.585474 | -0.076259 | measured historical full-run report |
| transverse | v6.8 | FPS | 71.237291 | 93.106440 | +21.869149 | measured historical full-run report |
| transverse | v6.8 | CUDA_FPS | 72.240983 | 93.316251 | +21.075268 | measured historical full-run report |
| transverse | v6.8 | peak_VRAM_MiB | 1374.683105 | 1383.566895 | +8.883789 | measured historical full-run report |
| transverse | v6.8 | training_wall_seconds | 4169.513143 | 3727.020385 | -442.492758 | measured historical full-run report |
| transverse | v6.9 | TRAIN_PSNR | 42.950653 | 43.111132 | +0.160479 | measured historical full-run report |
| transverse | v6.9 | TEST_PSNR | 32.998482 | 34.318835 | +1.320353 | measured historical full-run report |
| transverse | v6.9 | TRAIN_TEST_PSNR_gap | 9.952171 | 8.792297 | -1.159874 | measured historical full-run report |
| transverse | v6.9 | Fold_RGB_PSNR | 28.159539 | 29.002844 | +0.843305 | measured historical full-run report |
| transverse | v6.9 | SSIM | 0.949375 | 0.953780 | +0.004405 | measured historical full-run report |
| transverse | v6.9 | LPIPS_A | 0.233807 | 0.209412 | -0.024395 | measured historical full-run report |
| transverse | v6.9 | LPIPS_V | 0.354961 | 0.336603 | -0.018358 | measured historical full-run report |
| transverse | v6.9 | Depth_MSE_raw | 0.026005 | 0.021173 | -0.004832 | measured historical full-run report |
| transverse | v6.9 | Depth_MSE_normalized | 0.000319 | 0.000266 | -0.000053 | measured historical full-run report |
| transverse | v6.9 | Fold_Depth_RMSE | 0.345904 | 0.353126 | +0.007221 | measured historical full-run report |
| transverse | v6.9 | Fold_Depth_RMSE_normalized | 0.038632 | 0.039393 | +0.000761 | measured historical full-run report |
| transverse | v6.9 | CH | 0.118588 | 0.069321 | -0.049268 | measured historical full-run report |
| transverse | v6.9 | CH_pred_to_GT | 0.059289 | 0.017142 | -0.042147 | measured historical full-run report |
| transverse | v6.9 | CH_GT_to_pred | 0.059299 | 0.052179 | -0.007120 | measured historical full-run report |
| transverse | v6.9 | HD95 | 0.682305 | 0.585474 | -0.096831 | measured historical full-run report |
| transverse | v6.9 | HD95_pred_to_GT | 0.503562 | 0.249103 | -0.254458 | measured historical full-run report |
| transverse | v6.9 | HD95_GT_to_pred | 0.627080 | 0.585474 | -0.041606 | measured historical full-run report |
| transverse | v6.9 | FPS | 90.886712 | 93.106440 | +2.219728 | measured historical full-run report |
| transverse | v6.9 | CUDA_FPS | 91.092256 | 93.316251 | +2.223996 | measured historical full-run report |
| transverse | v6.9 | peak_VRAM_MiB | 1398.923340 | 1383.566895 | -15.356445 | measured historical full-run report |
| transverse | v6.9 | training_wall_seconds | 3385.860053 | 3727.020385 | +341.160332 | measured historical full-run report |
| transverse | v6.10 | TRAIN_PSNR | 42.762746 | 43.111132 | +0.348386 | measured historical full-run report |
| transverse | v6.10 | TEST_PSNR | 33.906160 | 34.318835 | +0.412676 | measured historical full-run report |
| transverse | v6.10 | TRAIN_TEST_PSNR_gap | 8.856587 | 8.792297 | -0.064290 | measured historical full-run report |
| transverse | v6.10 | Fold_RGB_PSNR | 28.365967 | 29.002844 | +0.636877 | measured historical full-run report |
| transverse | v6.10 | SSIM | 0.951017 | 0.953780 | +0.002763 | measured historical full-run report |
| transverse | v6.10 | LPIPS_A | 0.237954 | 0.209412 | -0.028541 | measured historical full-run report |
| transverse | v6.10 | LPIPS_V | 0.357684 | 0.336603 | -0.021081 | measured historical full-run report |
| transverse | v6.10 | Depth_MSE_raw | 0.028255 | 0.021173 | -0.007082 | measured historical full-run report |
| transverse | v6.10 | Depth_MSE_normalized | 0.000348 | 0.000266 | -0.000081 | measured historical full-run report |
| transverse | v6.10 | Fold_Depth_RMSE | 0.365402 | 0.353126 | -0.012276 | measured historical full-run report |
| transverse | v6.10 | Fold_Depth_RMSE_normalized | 0.040747 | 0.039393 | -0.001354 | measured historical full-run report |
| transverse | v6.10 | CH | 0.322719 | 0.069321 | -0.253399 | measured historical full-run report |
| transverse | v6.10 | CH_pred_to_GT | 0.276232 | 0.017142 | -0.259090 | measured historical full-run report |
| transverse | v6.10 | CH_GT_to_pred | 0.046488 | 0.052179 | +0.005691 | measured historical full-run report |
| transverse | v6.10 | HD95 | 1.447818 | 0.585474 | -0.862343 | measured historical full-run report |
| transverse | v6.10 | HD95_pred_to_GT | 1.447818 | 0.249103 | -1.198714 | measured historical full-run report |
| transverse | v6.10 | HD95_GT_to_pred | 0.548244 | 0.585474 | +0.037230 | measured historical full-run report |
| transverse | v6.10 | FPS | 47.246102 | 93.106440 | +45.860337 | measured historical full-run report |
| transverse | v6.10 | CUDA_FPS | 47.304529 | 93.316251 | +46.011722 | measured historical full-run report |
| transverse | v6.10 | peak_VRAM_MiB | 1476.159180 | 1383.566895 | -92.592285 | measured historical full-run report |
| transverse | v6.10 | training_wall_seconds | 3457.114340 | 3727.020385 | +269.906045 | measured historical full-run report |
| transverse | v6.11 | TRAIN_PSNR | 42.176638 | 43.111132 | +0.934494 | measured historical full-run report |
| transverse | v6.11 | TEST_PSNR | 33.582671 | 34.318835 | +0.736164 | measured historical full-run report |
| transverse | v6.11 | TRAIN_TEST_PSNR_gap | 8.593967 | 8.792297 | +0.198330 | measured historical full-run report |
| transverse | v6.11 | Fold_RGB_PSNR | 28.176672 | 29.002844 | +0.826172 | measured historical full-run report |
| transverse | v6.11 | SSIM | 0.949907 | 0.953780 | +0.003873 | measured historical full-run report |
| transverse | v6.11 | LPIPS_A | 0.247341 | 0.209412 | -0.037929 | measured historical full-run report |
| transverse | v6.11 | LPIPS_V | 0.365553 | 0.336603 | -0.028950 | measured historical full-run report |
| transverse | v6.11 | Depth_MSE_raw | 0.027301 | 0.021173 | -0.006128 | measured historical full-run report |
| transverse | v6.11 | Depth_MSE_normalized | 0.001546 | 0.000266 | -0.001279 | measured historical full-run report |
| transverse | v6.11 | Fold_Depth_RMSE | 0.348942 | 0.353126 | +0.004184 | measured historical full-run report |
| transverse | v6.11 | Fold_Depth_RMSE_normalized | 0.041764 | 0.039393 | -0.002371 | measured historical full-run report |
| transverse | v6.11 | CH | 0.135623 | 0.069321 | -0.066302 | measured historical full-run report |
| transverse | v6.11 | CH_pred_to_GT | 0.090902 | 0.017142 | -0.073760 | measured historical full-run report |
| transverse | v6.11 | CH_GT_to_pred | 0.044721 | 0.052179 | +0.007457 | measured historical full-run report |
| transverse | v6.11 | HD95 | 0.725170 | 0.585474 | -0.139696 | measured historical full-run report |
| transverse | v6.11 | HD95_pred_to_GT | 0.725170 | 0.249103 | -0.476067 | measured historical full-run report |
| transverse | v6.11 | HD95_GT_to_pred | 0.535979 | 0.585474 | +0.049496 | measured historical full-run report |
| transverse | v6.11 | FPS | 95.267880 | 93.106440 | -2.161440 | measured historical full-run report |
| transverse | v6.11 | CUDA_FPS | 95.492813 | 93.316251 | -2.176562 | measured historical full-run report |
| transverse | v6.11 | peak_VRAM_MiB | 1378.481934 | 1383.566895 | +5.084961 | measured historical full-run report |
| transverse | v6.11 | training_wall_seconds | 3030.339064 | 3727.020385 | +696.681322 | measured historical full-run report |
| transverse | v5_refine (task reference) | TEST_PSNR | 34.186500 | 34.318835 | +0.132335 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | Fold_RGB_PSNR | 29.261700 | 29.002844 | -0.258856 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | CH | 0.069200 | 0.069321 | +0.000121 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | HD95 | 0.595228 | 0.585474 | -0.009754 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | HD95_pred_to_GT | 0.223943 | 0.249103 | +0.025160 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | FPS | 107.320000 | 93.106440 | -14.213560 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | peak_VRAM_MiB | 990.000000 | 1383.566895 | +393.566895 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | TEST_PSNR | 34.292600 | 34.318835 | +0.026235 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | Depth_MSE_raw | 0.024816 | 0.021173 | -0.003643 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | Depth_MSE_normalized | 0.000313 | 0.000266 | -0.000047 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | CH | 0.070231 | 0.069321 | -0.000910 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | CH_pred_to_GT | 0.013801 | 0.017142 | +0.003341 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | HD95_pred_to_GT | 0.225096 | 0.249103 | +0.024007 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | clean_unified | TRAIN_PSNR | 29.646423 | 29.691406 | +0.044984 | measured historical full-run report |
| sigmoid2 | clean_unified | TEST_PSNR | 29.193160 | 29.254180 | +0.061020 | measured historical full-run report |
| sigmoid2 | clean_unified | TRAIN_TEST_PSNR_gap | 0.453263 | 0.437226 | -0.016037 | measured historical full-run report |
| sigmoid2 | clean_unified | Fold_RGB_PSNR | 30.492362 | 30.781328 | +0.288966 | measured historical full-run report |
| sigmoid2 | clean_unified | SSIM | 0.754314 | 0.758357 | +0.004044 | measured historical full-run report |
| sigmoid2 | clean_unified | LPIPS_A | 0.367459 | 0.353608 | -0.013851 | measured historical full-run report |
| sigmoid2 | clean_unified | LPIPS_V | 0.401600 | 0.397638 | -0.003961 | measured historical full-run report |
| sigmoid2 | clean_unified | Depth_MSE_raw | 16734.228984 | 15883.318366 | -850.910617 | measured historical full-run report |
| sigmoid2 | clean_unified | Depth_MSE_normalized | 0.009357 | 0.008780 | -0.000576 | measured historical full-run report |
| sigmoid2 | clean_unified | Fold_Depth_RMSE | 220.956840 | 215.456484 | -5.500356 | measured historical full-run report |
| sigmoid2 | clean_unified | Fold_Depth_RMSE_normalized | 0.155099 | 0.154873 | -0.000226 | measured historical full-run report |
| sigmoid2 | clean_unified | FPS | 49.478174 | 44.117696 | -5.360479 | measured historical full-run report |
| sigmoid2 | clean_unified | CUDA_FPS | 50.612963 | 45.416748 | -5.196215 | measured historical full-run report |
| sigmoid2 | clean_unified | peak_VRAM_MiB | 1747.097656 | 1747.287109 | +0.189453 | measured historical full-run report |
| sigmoid2 | clean_unified | inference_peak_VRAM_MiB | 864.883789 | 863.621582 | -1.262207 | measured historical full-run report |
| sigmoid2 | clean_unified | training_wall_seconds | 5095.905822 | 5391.338584 | +295.432762 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | TRAIN_PSNR | 29.624145 | 29.691406 | +0.067262 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | TEST_PSNR | 29.196771 | 29.254180 | +0.057409 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | TRAIN_TEST_PSNR_gap | 0.427374 | 0.437226 | +0.009853 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | Fold_RGB_PSNR | 30.535785 | 30.781328 | +0.245543 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | SSIM | 0.755145 | 0.758357 | +0.003212 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | LPIPS_A | 0.367822 | 0.353608 | -0.014213 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | LPIPS_V | 0.403211 | 0.397638 | -0.005573 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | Depth_MSE_normalized | 0.008766 | 0.008780 | +0.000014 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | Fold_Depth_RMSE_normalized | 0.156463 | 0.154873 | -0.001590 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | FPS | 67.106977 | 44.117696 | -22.989282 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | CUDA_FPS | 67.200467 | 45.416748 | -21.783719 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | peak_VRAM_MiB | 1743.244141 | 1747.287109 | +4.042969 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | training_wall_seconds | 4530.320131 | 5391.338584 | +861.018453 | measured historical full-run report |
| sigmoid2 | v6.7 | TRAIN_PSNR | 29.690840 | 29.691406 | +0.000567 | measured historical full-run report |
| sigmoid2 | v6.7 | TEST_PSNR | 29.266947 | 29.254180 | -0.012766 | measured historical full-run report |
| sigmoid2 | v6.7 | TRAIN_TEST_PSNR_gap | 0.423893 | 0.437226 | +0.013333 | measured historical full-run report |
| sigmoid2 | v6.7 | Fold_RGB_PSNR | 30.558731 | 30.781328 | +0.222597 | measured historical full-run report |
| sigmoid2 | v6.7 | SSIM | 0.755424 | 0.758357 | +0.002933 | measured historical full-run report |
| sigmoid2 | v6.7 | LPIPS_A | 0.366862 | 0.353608 | -0.013254 | measured historical full-run report |
| sigmoid2 | v6.7 | LPIPS_V | 0.399526 | 0.397638 | -0.001887 | measured historical full-run report |
| sigmoid2 | v6.7 | Depth_MSE_normalized | 0.008839 | 0.008780 | -0.000059 | measured historical full-run report |
| sigmoid2 | v6.7 | Fold_Depth_RMSE_normalized | 0.152617 | 0.154873 | +0.002256 | measured historical full-run report |
| sigmoid2 | v6.7 | FPS | 66.188966 | 44.117696 | -22.071271 | measured historical full-run report |
| sigmoid2 | v6.7 | CUDA_FPS | 66.280191 | 45.416748 | -20.863443 | measured historical full-run report |
| sigmoid2 | v6.7 | peak_VRAM_MiB | 1742.974609 | 1747.287109 | +4.312500 | measured historical full-run report |
| sigmoid2 | v6.7 | training_wall_seconds | 4873.066027 | 5391.338584 | +518.272557 | measured historical full-run report |
| sigmoid2 | v6.8 | TRAIN_PSNR | 29.623340 | 29.691406 | +0.068066 | measured historical full-run report |
| sigmoid2 | v6.8 | TEST_PSNR | 29.166714 | 29.254180 | +0.087466 | measured historical full-run report |
| sigmoid2 | v6.8 | TRAIN_TEST_PSNR_gap | 0.456626 | 0.437226 | -0.019400 | measured historical full-run report |
| sigmoid2 | v6.8 | Fold_RGB_PSNR | 30.503123 | 30.781328 | +0.278205 | measured historical full-run report |
| sigmoid2 | v6.8 | SSIM | 0.753455 | 0.758357 | +0.004903 | measured historical full-run report |
| sigmoid2 | v6.8 | LPIPS_A | 0.369638 | 0.353608 | -0.016030 | measured historical full-run report |
| sigmoid2 | v6.8 | LPIPS_V | 0.402796 | 0.397638 | -0.005157 | measured historical full-run report |
| sigmoid2 | v6.8 | Depth_MSE_normalized | 0.009501 | 0.008780 | -0.000721 | measured historical full-run report |
| sigmoid2 | v6.8 | Fold_Depth_RMSE_normalized | 0.158759 | 0.154873 | -0.003886 | measured historical full-run report |
| sigmoid2 | v6.8 | FPS | 49.293178 | 44.117696 | -5.175482 | measured historical full-run report |
| sigmoid2 | v6.8 | CUDA_FPS | 50.125496 | 45.416748 | -4.708749 | measured historical full-run report |
| sigmoid2 | v6.8 | peak_VRAM_MiB | 1743.030762 | 1747.287109 | +4.256348 | measured historical full-run report |
| sigmoid2 | v6.8 | training_wall_seconds | 5517.193244 | 5391.338584 | -125.854660 | measured historical full-run report |
| sigmoid2 | v6.9 | TRAIN_PSNR | 29.535569 | 29.691406 | +0.155837 | measured historical full-run report |
| sigmoid2 | v6.9 | TEST_PSNR | 29.126938 | 29.254180 | +0.127242 | measured historical full-run report |
| sigmoid2 | v6.9 | TRAIN_TEST_PSNR_gap | 0.408631 | 0.437226 | +0.028595 | measured historical full-run report |
| sigmoid2 | v6.9 | Fold_RGB_PSNR | 30.383658 | 30.781328 | +0.397670 | measured historical full-run report |
| sigmoid2 | v6.9 | SSIM | 0.752454 | 0.758357 | +0.005903 | measured historical full-run report |
| sigmoid2 | v6.9 | LPIPS_A | 0.375837 | 0.353608 | -0.022228 | measured historical full-run report |
| sigmoid2 | v6.9 | LPIPS_V | 0.407573 | 0.397638 | -0.009934 | measured historical full-run report |
| sigmoid2 | v6.9 | Depth_MSE_normalized | 0.010513 | 0.008780 | -0.001733 | measured historical full-run report |
| sigmoid2 | v6.9 | Fold_Depth_RMSE_normalized | 0.171093 | 0.154873 | -0.016220 | measured historical full-run report |
| sigmoid2 | v6.9 | FPS | 65.487245 | 44.117696 | -21.369549 | measured historical full-run report |
| sigmoid2 | v6.9 | CUDA_FPS | 65.578904 | 45.416748 | -20.162156 | measured historical full-run report |
| sigmoid2 | v6.9 | peak_VRAM_MiB | 1777.729004 | 1747.287109 | -30.441895 | measured historical full-run report |
| sigmoid2 | v6.9 | training_wall_seconds | 4714.316757 | 5391.338584 | +677.021827 | measured historical full-run report |
| sigmoid2 | v6.10 | TRAIN_PSNR | 29.661034 | 29.691406 | +0.030373 | measured historical full-run report |
| sigmoid2 | v6.10 | TEST_PSNR | 29.224629 | 29.254180 | +0.029551 | measured historical full-run report |
| sigmoid2 | v6.10 | TRAIN_TEST_PSNR_gap | 0.436404 | 0.437226 | +0.000822 | measured historical full-run report |
| sigmoid2 | v6.10 | Fold_RGB_PSNR | 30.582878 | 30.781328 | +0.198450 | measured historical full-run report |
| sigmoid2 | v6.10 | SSIM | 0.754623 | 0.758357 | +0.003734 | measured historical full-run report |
| sigmoid2 | v6.10 | LPIPS_A | 0.364696 | 0.353608 | -0.011087 | measured historical full-run report |
| sigmoid2 | v6.10 | LPIPS_V | 0.400336 | 0.397638 | -0.002697 | measured historical full-run report |
| sigmoid2 | v6.10 | Depth_MSE_normalized | 0.009090 | 0.008780 | -0.000310 | measured historical full-run report |
| sigmoid2 | v6.10 | Fold_Depth_RMSE_normalized | 0.150822 | 0.154873 | +0.004051 | measured historical full-run report |
| sigmoid2 | v6.10 | FPS | 65.073340 | 44.117696 | -20.955645 | measured historical full-run report |
| sigmoid2 | v6.10 | CUDA_FPS | 65.201664 | 45.416748 | -19.784916 | measured historical full-run report |
| sigmoid2 | v6.10 | peak_VRAM_MiB | 1842.141602 | 1747.287109 | -94.854492 | measured historical full-run report |
| sigmoid2 | v6.10 | training_wall_seconds | 4582.548600 | 5391.338584 | +808.789984 | measured historical full-run report |
| sigmoid2 | v6.11 | TRAIN_PSNR | 29.814041 | 29.691406 | -0.122635 | measured historical full-run report |
| sigmoid2 | v6.11 | TEST_PSNR | 29.320408 | 29.254180 | -0.066228 | measured historical full-run report |
| sigmoid2 | v6.11 | TRAIN_TEST_PSNR_gap | 0.493633 | 0.437226 | -0.056407 | measured historical full-run report |
| sigmoid2 | v6.11 | Fold_RGB_PSNR | 30.644010 | 30.781328 | +0.137318 | measured historical full-run report |
| sigmoid2 | v6.11 | SSIM | 0.756040 | 0.758357 | +0.002317 | measured historical full-run report |
| sigmoid2 | v6.11 | LPIPS_A | 0.356833 | 0.353608 | -0.003225 | measured historical full-run report |
| sigmoid2 | v6.11 | LPIPS_V | 0.397519 | 0.397638 | +0.000120 | measured historical full-run report |
| sigmoid2 | v6.11 | Depth_MSE_normalized | 0.009553 | 0.008780 | -0.000772 | measured historical full-run report |
| sigmoid2 | v6.11 | Fold_Depth_RMSE_normalized | 0.157101 | 0.154873 | -0.002228 | measured historical full-run report |
| sigmoid2 | v6.11 | FPS | 65.638716 | 44.117696 | -21.521020 | measured historical full-run report |
| sigmoid2 | v6.11 | CUDA_FPS | 65.726438 | 45.416748 | -20.309690 | measured historical full-run report |
| sigmoid2 | v6.11 | peak_VRAM_MiB | 1763.127930 | 1747.287109 | -15.840820 | measured historical full-run report |
| sigmoid2 | v6.11 | training_wall_seconds | 4583.041695 | 5391.338584 | +808.296889 | measured historical full-run report |
| sigmoid2 | v5 (task reference) | TEST_PSNR | 29.215600 | 29.254180 | +0.038580 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v5 (task reference) | Fold_RGB_PSNR | 30.573600 | 30.781328 | +0.207728 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v5 (task reference) | LPIPS_A | 0.347440 | 0.353608 | +0.006168 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v5 (task reference) | FPS | 67.120000 | 44.117696 | -23.002304 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v5 (task reference) | peak_VRAM_MiB | 1757.000000 | 1747.287109 | -9.712891 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v6.2 (task reference) | TEST_PSNR | 29.217300 | 29.254180 | +0.036880 | user-provided historical values; original checkpoint unavailable |

## Source and schedule audit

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

