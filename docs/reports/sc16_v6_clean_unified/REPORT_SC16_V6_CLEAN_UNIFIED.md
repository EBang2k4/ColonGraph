# SC16_v6_clean_unified — fresh seed0

100 completed coarse Adam updates +30000 fine updates. Miniconda, two GPUs, one gamma-controlled protocol. All final metrics use full TEST; TRAIN PSNR uses all TRAIN.

| Metric | transverse | sigmoid2 |
|---|---:|---:|
| TRAIN_PSNR | 42.98555686950684 | 29.64642276461162 |
| TEST_PSNR | 34.24936346054077 | 29.193159951104057 |
| TRAIN_TEST_PSNR_gap | 8.736193408966066 | 0.45326281350756403 |
| Fold_RGB_PSNR | 28.89839455604553 | 30.49236186345418 |
| SSIM | 0.9536185202002525 | 0.754313502046797 |
| LPIPS_A | 0.21558904469013215 | 0.36745914195974666 |
| LPIPS_V | 0.3425130471587181 | 0.4015997159812186 |
| Depth_MSE_raw | 0.0230671254103072 | 16734.2289835612 |
| Depth_MSE_normalized | 0.00029135900744222456 | 0.0093566017328865 |
| Fold_Depth_RMSE | 0.35178104653954506 | 220.95684009128146 |
| Fold_Depth_RMSE_normalized | 0.03940731216222048 | 0.15509937434560722 |
| CH | 0.07708694139182344 | N/A |
| CH_pred_to_GT | 0.02613059166976947 | N/A |
| CH_GT_to_pred | 0.05095634972205398 | N/A |
| HD95 | 0.5699534781213909 | N/A |
| HD95_pred_to_GT | 0.29646413955457623 | N/A |
| HD95_GT_to_pred | 0.5699534781213909 | N/A |
| FPS | 93.42279054572923 | 49.478174233558235 |
| CUDA_FPS | 93.63773994196463 | 50.61296335329545 |
| peak_VRAM_MiB | 1386.14794921875 | 1747.09765625 |
| inference_peak_VRAM_MiB | 613.23681640625 | 864.8837890625 |
| training_wall_seconds | 3939.505051717977 | 5095.905822396977 |
| gamma_auto | 0.9995195069441672 | 2.927923093148669e-12 |
| depth_modality | metric GT in native dataset coordinates | estimated prior; raw prior error is not metric GT |

C3VD raw/fold depth columns measure an estimated prior; geometry CH/HD95 are unavailable there. Physical mm conversion is not verified. FPS and CUDA_FPS measure render only; peak_VRAM_MiB is training PyTorch peak allocation.

## Requested transverse geometry targets

| Metric | Measured | Target | Pass |
|---|---:|---:|---|
| CH | 0.077087 | <= 0.07 | False |
| HD95 | 0.569953 | <= 0.6 | True |
| Depth_MSE_raw | 0.023067 | <= 0.025 | True |

## Historical comparisons

| Scene | Version | Metric | Prior | Clean | Delta | Provenance |
|---|---|---|---:|---:|---:|---|
| transverse | v6.4 J8 | TEST_PSNR | 34.639143 | 34.249363 | -0.389780 | measured historical full-run report |
| transverse | v6.4 J8 | Fold_RGB_PSNR | 29.626701 | 28.898395 | -0.728306 | measured historical full-run report |
| transverse | v6.4 J8 | LPIPS_A | 0.247252 | 0.215589 | -0.031663 | measured historical full-run report |
| transverse | v6.4 J8 | Depth_MSE_raw | 0.026432 | 0.023067 | -0.003365 | measured historical full-run report |
| transverse | v6.4 J8 | Depth_MSE_normalized | 0.000616 | 0.000291 | -0.000325 | measured historical full-run report |
| transverse | v6.4 J8 | CH | 0.373947 | 0.077087 | -0.296860 | measured historical full-run report |
| transverse | v6.4 J8 | HD95 | 1.460937 | 0.569953 | -0.890984 | measured historical full-run report |
| transverse | v6.4 J8 | CH_pred_to_GT | 0.324437 | 0.026131 | -0.298306 | measured historical full-run report |
| transverse | v6.4 J8 | HD95_pred_to_GT | 1.460937 | 0.296464 | -1.164473 | measured historical full-run report |
| transverse | v6.4 J8 | HD95_GT_to_pred | 0.539095 | 0.569953 | +0.030858 | measured historical full-run report |
| transverse | v6.4 J8 | FPS | 96.316647 | 93.422791 | -2.893856 | measured historical full-run report |
| transverse | v6.4 J8 | peak_VRAM_MiB | 1377.883789 | 1386.147949 | +8.264160 | measured historical full-run report |
| transverse | v6.7 | TEST_PSNR | 34.593518 | 34.249363 | -0.344155 | measured historical full-run report |
| transverse | v6.7 | Fold_RGB_PSNR | 29.709284 | 28.898395 | -0.810890 | measured historical full-run report |
| transverse | v6.7 | LPIPS_A | 0.238420 | 0.215589 | -0.022831 | measured historical full-run report |
| transverse | v6.7 | Depth_MSE_raw | 0.027698 | 0.023067 | -0.004631 | measured historical full-run report |
| transverse | v6.7 | Depth_MSE_normalized | 0.000348 | 0.000291 | -0.000056 | measured historical full-run report |
| transverse | v6.7 | CH | 0.851887 | 0.077087 | -0.774800 | measured historical full-run report |
| transverse | v6.7 | HD95 | 2.299794 | 0.569953 | -1.729841 | measured historical full-run report |
| transverse | v6.7 | CH_pred_to_GT | 0.815641 | 0.026131 | -0.789511 | measured historical full-run report |
| transverse | v6.7 | HD95_pred_to_GT | 2.299794 | 0.296464 | -2.003330 | measured historical full-run report |
| transverse | v6.7 | HD95_GT_to_pred | 0.474178 | 0.569953 | +0.095775 | measured historical full-run report |
| transverse | v6.7 | FPS | 95.401000 | 93.422791 | -1.978209 | measured historical full-run report |
| transverse | v6.7 | peak_VRAM_MiB | 1372.304199 | 1386.147949 | +13.843750 | measured historical full-run report |
| transverse | v6.8 | TEST_PSNR | 31.796907 | 34.249363 | +2.452456 | measured historical full-run report |
| transverse | v6.8 | Fold_RGB_PSNR | 27.404999 | 28.898395 | +1.493396 | measured historical full-run report |
| transverse | v6.8 | LPIPS_A | 0.229085 | 0.215589 | -0.013496 | measured historical full-run report |
| transverse | v6.8 | Depth_MSE_raw | 0.037122 | 0.023067 | -0.014055 | measured historical full-run report |
| transverse | v6.8 | Depth_MSE_normalized | 0.000476 | 0.000291 | -0.000184 | measured historical full-run report |
| transverse | v6.8 | CH | 0.097868 | 0.077087 | -0.020781 | measured historical full-run report |
| transverse | v6.8 | HD95 | 0.661733 | 0.569953 | -0.091779 | measured historical full-run report |
| transverse | v6.8 | CH_pred_to_GT | 0.031518 | 0.026131 | -0.005388 | measured historical full-run report |
| transverse | v6.8 | HD95_pred_to_GT | 0.369010 | 0.296464 | -0.072545 | measured historical full-run report |
| transverse | v6.8 | HD95_GT_to_pred | 0.661733 | 0.569953 | -0.091779 | measured historical full-run report |
| transverse | v6.8 | FPS | 71.237291 | 93.422791 | +22.185500 | measured historical full-run report |
| transverse | v6.8 | peak_VRAM_MiB | 1374.683105 | 1386.147949 | +11.464844 | measured historical full-run report |
| transverse | v6.9 | TEST_PSNR | 32.998482 | 34.249363 | +1.250881 | measured historical full-run report |
| transverse | v6.9 | Fold_RGB_PSNR | 28.159539 | 28.898395 | +0.738855 | measured historical full-run report |
| transverse | v6.9 | LPIPS_A | 0.233807 | 0.215589 | -0.018218 | measured historical full-run report |
| transverse | v6.9 | Depth_MSE_raw | 0.026005 | 0.023067 | -0.002938 | measured historical full-run report |
| transverse | v6.9 | Depth_MSE_normalized | 0.000319 | 0.000291 | -0.000028 | measured historical full-run report |
| transverse | v6.9 | CH | 0.118588 | 0.077087 | -0.041501 | measured historical full-run report |
| transverse | v6.9 | HD95 | 0.682305 | 0.569953 | -0.112351 | measured historical full-run report |
| transverse | v6.9 | CH_pred_to_GT | 0.059289 | 0.026131 | -0.033159 | measured historical full-run report |
| transverse | v6.9 | HD95_pred_to_GT | 0.503562 | 0.296464 | -0.207098 | measured historical full-run report |
| transverse | v6.9 | HD95_GT_to_pred | 0.627080 | 0.569953 | -0.057127 | measured historical full-run report |
| transverse | v6.9 | FPS | 90.886712 | 93.422791 | +2.536079 | measured historical full-run report |
| transverse | v6.9 | peak_VRAM_MiB | 1398.923340 | 1386.147949 | -12.775391 | measured historical full-run report |
| transverse | v6.10 | TEST_PSNR | 33.906160 | 34.249363 | +0.343204 | measured historical full-run report |
| transverse | v6.10 | Fold_RGB_PSNR | 28.365967 | 28.898395 | +0.532427 | measured historical full-run report |
| transverse | v6.10 | LPIPS_A | 0.237954 | 0.215589 | -0.022365 | measured historical full-run report |
| transverse | v6.10 | Depth_MSE_raw | 0.028255 | 0.023067 | -0.005188 | measured historical full-run report |
| transverse | v6.10 | Depth_MSE_normalized | 0.000348 | 0.000291 | -0.000056 | measured historical full-run report |
| transverse | v6.10 | CH | 0.322719 | 0.077087 | -0.245632 | measured historical full-run report |
| transverse | v6.10 | HD95 | 1.447818 | 0.569953 | -0.877864 | measured historical full-run report |
| transverse | v6.10 | CH_pred_to_GT | 0.276232 | 0.026131 | -0.250101 | measured historical full-run report |
| transverse | v6.10 | HD95_pred_to_GT | 1.447818 | 0.296464 | -1.151353 | measured historical full-run report |
| transverse | v6.10 | HD95_GT_to_pred | 0.548244 | 0.569953 | +0.021709 | measured historical full-run report |
| transverse | v6.10 | FPS | 47.246102 | 93.422791 | +46.176688 | measured historical full-run report |
| transverse | v6.10 | peak_VRAM_MiB | 1476.159180 | 1386.147949 | -90.011230 | measured historical full-run report |
| transverse | v6.11 | TEST_PSNR | 33.582671 | 34.249363 | +0.666692 | measured historical full-run report |
| transverse | v6.11 | Fold_RGB_PSNR | 28.176672 | 28.898395 | +0.721723 | measured historical full-run report |
| transverse | v6.11 | LPIPS_A | 0.247341 | 0.215589 | -0.031752 | measured historical full-run report |
| transverse | v6.11 | Depth_MSE_raw | 0.027301 | 0.023067 | -0.004233 | measured historical full-run report |
| transverse | v6.11 | Depth_MSE_normalized | 0.001546 | 0.000291 | -0.001254 | measured historical full-run report |
| transverse | v6.11 | CH | 0.135623 | 0.077087 | -0.058536 | measured historical full-run report |
| transverse | v6.11 | HD95 | 0.725170 | 0.569953 | -0.155217 | measured historical full-run report |
| transverse | v6.11 | CH_pred_to_GT | 0.090902 | 0.026131 | -0.064771 | measured historical full-run report |
| transverse | v6.11 | HD95_pred_to_GT | 0.725170 | 0.296464 | -0.428706 | measured historical full-run report |
| transverse | v6.11 | HD95_GT_to_pred | 0.535979 | 0.569953 | +0.033975 | measured historical full-run report |
| transverse | v6.11 | FPS | 95.267880 | 93.422791 | -1.845089 | measured historical full-run report |
| transverse | v6.11 | peak_VRAM_MiB | 1378.481934 | 1386.147949 | +7.666016 | measured historical full-run report |
| transverse | v5_refine (task reference) | TEST_PSNR | 34.186500 | 34.249363 | +0.062863 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | Fold_RGB_PSNR | 29.261700 | 28.898395 | -0.363305 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | CH | 0.069200 | 0.077087 | +0.007887 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | HD95 | 0.595228 | 0.569953 | -0.025275 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | HD95_pred_to_GT | 0.223943 | 0.296464 | +0.072521 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | FPS | 107.320000 | 93.422791 | -13.897209 | user-provided historical values; original checkpoint unavailable |
| transverse | v5_refine (task reference) | peak_VRAM_MiB | 990.000000 | 1386.147949 | +396.147949 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | TEST_PSNR | 34.292600 | 34.249363 | -0.043237 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | Depth_MSE_raw | 0.024816 | 0.023067 | -0.001749 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | Depth_MSE_normalized | 0.000313 | 0.000291 | -0.000022 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | CH | 0.070231 | 0.077087 | +0.006856 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | CH_pred_to_GT | 0.013801 | 0.026131 | +0.012330 | user-provided historical values; original checkpoint unavailable |
| transverse | v6.2 (task reference) | HD95_pred_to_GT | 0.225096 | 0.296464 | +0.071368 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v6.4 J8 | TEST_PSNR | 29.196771 | 29.193160 | -0.003611 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | Fold_RGB_PSNR | 30.535785 | 30.492362 | -0.043423 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | LPIPS_A | 0.367822 | 0.367459 | -0.000363 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | Depth_MSE_normalized | 0.008766 | 0.009357 | +0.000591 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | FPS | 67.106977 | 49.478174 | -17.628803 | measured historical full-run report |
| sigmoid2 | v6.4 J8 | peak_VRAM_MiB | 1743.244141 | 1747.097656 | +3.853516 | measured historical full-run report |
| sigmoid2 | v6.7 | TEST_PSNR | 29.266947 | 29.193160 | -0.073787 | measured historical full-run report |
| sigmoid2 | v6.7 | Fold_RGB_PSNR | 30.558731 | 30.492362 | -0.066369 | measured historical full-run report |
| sigmoid2 | v6.7 | LPIPS_A | 0.366862 | 0.367459 | +0.000597 | measured historical full-run report |
| sigmoid2 | v6.7 | Depth_MSE_normalized | 0.008839 | 0.009357 | +0.000517 | measured historical full-run report |
| sigmoid2 | v6.7 | FPS | 66.188966 | 49.478174 | -16.710792 | measured historical full-run report |
| sigmoid2 | v6.7 | peak_VRAM_MiB | 1742.974609 | 1747.097656 | +4.123047 | measured historical full-run report |
| sigmoid2 | v6.8 | TEST_PSNR | 29.166714 | 29.193160 | +0.026446 | measured historical full-run report |
| sigmoid2 | v6.8 | Fold_RGB_PSNR | 30.503123 | 30.492362 | -0.010761 | measured historical full-run report |
| sigmoid2 | v6.8 | LPIPS_A | 0.369638 | 0.367459 | -0.002179 | measured historical full-run report |
| sigmoid2 | v6.8 | Depth_MSE_normalized | 0.009501 | 0.009357 | -0.000145 | measured historical full-run report |
| sigmoid2 | v6.8 | FPS | 49.293178 | 49.478174 | +0.184996 | measured historical full-run report |
| sigmoid2 | v6.8 | peak_VRAM_MiB | 1743.030762 | 1747.097656 | +4.066895 | measured historical full-run report |
| sigmoid2 | v6.9 | TEST_PSNR | 29.126938 | 29.193160 | +0.066222 | measured historical full-run report |
| sigmoid2 | v6.9 | Fold_RGB_PSNR | 30.383658 | 30.492362 | +0.108704 | measured historical full-run report |
| sigmoid2 | v6.9 | LPIPS_A | 0.375837 | 0.367459 | -0.008377 | measured historical full-run report |
| sigmoid2 | v6.9 | Depth_MSE_normalized | 0.010513 | 0.009357 | -0.001157 | measured historical full-run report |
| sigmoid2 | v6.9 | FPS | 65.487245 | 49.478174 | -16.009071 | measured historical full-run report |
| sigmoid2 | v6.9 | peak_VRAM_MiB | 1777.729004 | 1747.097656 | -30.631348 | measured historical full-run report |
| sigmoid2 | v6.10 | TEST_PSNR | 29.224629 | 29.193160 | -0.031469 | measured historical full-run report |
| sigmoid2 | v6.10 | Fold_RGB_PSNR | 30.582878 | 30.492362 | -0.090516 | measured historical full-run report |
| sigmoid2 | v6.10 | LPIPS_A | 0.364696 | 0.367459 | +0.002763 | measured historical full-run report |
| sigmoid2 | v6.10 | Depth_MSE_normalized | 0.009090 | 0.009357 | +0.000266 | measured historical full-run report |
| sigmoid2 | v6.10 | FPS | 65.073340 | 49.478174 | -15.595166 | measured historical full-run report |
| sigmoid2 | v6.10 | peak_VRAM_MiB | 1842.141602 | 1747.097656 | -95.043945 | measured historical full-run report |
| sigmoid2 | v6.11 | TEST_PSNR | 29.320408 | 29.193160 | -0.127248 | measured historical full-run report |
| sigmoid2 | v6.11 | Fold_RGB_PSNR | 30.644010 | 30.492362 | -0.151648 | measured historical full-run report |
| sigmoid2 | v6.11 | LPIPS_A | 0.356833 | 0.367459 | +0.010626 | measured historical full-run report |
| sigmoid2 | v6.11 | Depth_MSE_normalized | 0.009553 | 0.009357 | -0.000196 | measured historical full-run report |
| sigmoid2 | v6.11 | FPS | 65.638716 | 49.478174 | -16.160542 | measured historical full-run report |
| sigmoid2 | v6.11 | peak_VRAM_MiB | 1763.127930 | 1747.097656 | -16.030273 | measured historical full-run report |
| sigmoid2 | v5 (task reference) | TEST_PSNR | 29.215600 | 29.193160 | -0.022440 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v5 (task reference) | Fold_RGB_PSNR | 30.573600 | 30.492362 | -0.081238 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v5 (task reference) | LPIPS_A | 0.347440 | 0.367459 | +0.020019 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v5 (task reference) | FPS | 67.120000 | 49.478174 | -17.641826 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v5 (task reference) | peak_VRAM_MiB | 1757.000000 | 1747.097656 | -9.902344 | user-provided historical values; original checkpoint unavailable |
| sigmoid2 | v6.2 (task reference) | TEST_PSNR | 29.217300 | 29.193160 | -0.024140 | user-provided historical values; original checkpoint unavailable |

## Source and schedule audit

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

