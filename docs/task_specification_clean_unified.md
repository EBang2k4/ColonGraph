# TASK FOR CODEX: SC16_v6_clean_unified — CLEAN UNIFIED PROTOCOL DIRECTLY FROM INSTALLED `v5_refine` SOURCE WITH EQUAL NORMALIZED-DEPTH & BALANCED SCHEDULES

## 1. OBJECTIVE & RATIONALE
Step 1 of `v6.12` confirmed that post-hoc particle filtering/co-motion (`v6.8 .. v6.12`) degrades `TEST_PSNR`.
We now finalize the architecture with a **100% clean, simple, unified protocol (`SC16_v6_clean_unified`)** that prioritizes **strong, reliable 3D geometry (`CH <= 0.070`, `HD95 <= 0.60`, `Depth_MSE_raw <= 0.025`) on `data_transverse` (`DynamicColon`) alongside high, stable `PSNR` and `Fold_RGB_PSNR` on both `data_transverse` and `c1_sigmoid2_t4_v4` (`sigmoid2`)**, without any fragile visibility-filtering or co-motion heuristics.

As documented in `report(5)_3.md`, `report(5)_6.md`, and the source audit in `report(5)_8.md`:
- The **installed `v5_refine` source** on disk (with `2,400` deterministic FPS geometry nodes, `2,000` appearance nodes, `EMA 0.002`, `normalized-depth` retained equally in both modes, and `raw/tail/flatness` ramped at `6k..10k` and held to `30k`) naturally achieved:
  - **`transverse`:** `CH = 0.069200`, `HD95 = 0.595228`, `HD95_pred_to_GT = 0.223943`, `TEST_PSNR = 34.1865 dB`, `Fold_RGB_PSNR = 29.2617 dB`, `FPS = 107.32 FPS`, `VRAM = 990 MiB`.
  - **`sigmoid2` (`v5` branch):** `TEST_PSNR = 29.2156 dB`, `Fold_RGB_PSNR = 30.5736 dB`, `LPIPS_A = 0.347440`, `FPS = 67.12 FPS`, `VRAM = 1,757 MiB`.
- Similarly, **`SC16_v6_2`** achieved `CH = 0.070231`, `CH_pred_to_GT = 0.013801`, `HD95_pred_to_GT = 0.225096`, `Depth_MSE_raw = 0.024816`, `Depth_MSE_normalized = 0.000313`, `transverse TEST_PSNR = 34.2926 dB`, and `sigmoid2 TEST_PSNR = 29.2173 dB`.

---

## 2. EXACT SPECIFICATION FOR `SC16_v6_clean_unified`

Start directly from the **installed `v5_refine` source code** on disk (audited in `report(5)_8.md`) and unify its $\gamma=0$ (`v5`) and $\gamma=1$ (`v5_refine`) branches using **ONLY the continuous Step-100 gate `gamma_auto`**, removing all experimental modifications from `v6.4 .. v6.12`:

1. **Remove ALL `v6.4 .. v6.12` Experimental Hacks:**
   - NO `front_comotion`, NO `trusted_1hop`, NO `SC-16` particle propagation loops, NO `L_unobs_guard`, NO `macro_scale` zero-damping, NO `10-channel node gate` at Step 5k, NO `400` coarse-gradient importance nodes, and NO `100% uniform queue` override.

2. **Exact Installed `v5_refine` Backbone (`2,400` Geometry Nodes / `2,000` Appearance Nodes):**
   - Use the exact installed `v5_refine` node initialization (`2,400` deterministic FPS geometry nodes and `2,000` FPS appearance nodes).
   - Keep the exact installed `v5_refine` `Coarse100` (`L_Euc16`), post-coarse `PCA48 SC-16` surface graph construction, Step-2,000 `G3` construction (with native `K4` repair), Step-5,000 `J8` expansion and KL-regularized skinning, and Step-10,000 `U8 Harmonic` (`150` controllers).
   - Unify the `Tri-Head` network width (`96` channels for $\gamma=0$ vs `64` channels for $\gamma=1$ in `v5_refine`) via the clean `v6.2` continuous `top32` channel gate:
     - Use the 96-wide `Tri-Head` trunk and multiply the top 32 channels (`[:, 64:96]`) of each hidden layer activation by `(1.0 - gamma_auto)` (bypassed with exact identity when `gamma_auto < 1e-6`).

3. **Equal Base Depth & RGB Schedules + `gamma_auto`-Weighted Metric Geometry (Exact `installed v5_refine` Schedule):**
   - Compute the continuous rational gate once at Step 100:
     ```python
     gamma_auto = 1.0 / (1.0 + (r_100 / 1.0) ** 4)
     ```
     (`gamma_auto = 2.93e-12` on `sigmoid2`; `gamma_auto = 0.99952` on `transverse`).
   - **Equal `normalized-depth` weight (`1.0` on BOTH scenes):** Retain the exact `v5` / `v5_refine` `normalized-depth` schedule with equal weight (`1.0`, NOT multiplied by `1 - gamma_auto`) on both scenes, exactly as found in the audited `installed v5_refine` source!
   - **Metric depth terms (`raw-depth`, `tail-depth`, `flatness`):** Use the exact installed `v5_refine` metric depth loss formulations, schedules (`6k..10k` ramp or post-10k ramp as in `installed v5_refine`, **held constant to Step 30,000 without late release**), and base weights, multiplied by `gamma_auto`.
   - **Canonical EMA & M2:** Use the exact installed `v5_refine` `L_M2 = 0.01 * (E_node + E_micro + E_canon)` and `EMA` rate (`0.002` or native `v5_refine` setting) without any Step-10k overwrite.
   - **RGB Schedule, Frame Sampler & Step-10k Boundary Micro Factor:**
     - Interpolate the RGB schedule, residual/uniform sampler share, and Step-10k `boundary_mask` `Micro` factor (`1.0` when $\gamma=0$ vs native `v5_refine` boundary mask with `0.15` for `vis >= 3` and `0.0` for `vis < 3` when $\gamma=1$) linearly between the installed `v5` ($\gamma=0$) and `v5_refine` ($\gamma=1$) settings using `gamma_auto`:
       ```python
       # For any hyperparameter h that differed between v5 (h_0) and v5_refine (h_1):
       h_unified = (1.0 - gamma_auto) * h_0 + gamma_auto * h_1
       ```
     - Because `gamma_auto = 2.93e-12` on `sigmoid2` and `0.99952` on `transverse`, this single unified equation is **100% mathematically free of dataset conditionals** while reproducing the exact proven behavior of `SC16_v5` on `sigmoid2` and `SC16_v5_refine` on `transverse`!

---

## 3. EXECUTION & REPORTING
1. Document the exact parameter/schedule mapping from the installed `v5_refine` source in `docs/v6_clean_unified_audit.md`.
2. Run fresh seed 0 (`100 coarse + 30,000 fine`) on both `data_transverse` and `c1_sigmoid2_t4_v4`.
3. Report the full evaluation table (`TRAIN_PSNR`, `TEST_PSNR`, `Fold_RGB_PSNR`, `SSIM`, `LPIPS_A`, `LPIPS_V`, `Depth_MSE_raw`, `Depth_MSE_normalized`, `Fold_Depth_RMSE`, `CH`, `CH_pred_to_GT`, `CH_GT_to_pred`, `HD95`, `HD95_pred_to_GT`, `HD95_GT_to_pred`, `FPS`, `CUDA_FPS`, `peak_VRAM_MiB`, `gamma_auto`) and comparison table against prior runs.