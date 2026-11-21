# TASK FOR CODEX: SC16_v6_clean_plus — FINE-TUNE 4 SCHEDULE COEFFICIENTS ON `SC16_v6_clean_unified` TO LOWER `transverse` `CH` (`<= 0.068`) AND BOOST `TEST_PSNR` & `Fold_RGB_PSNR`

## 1. ANALYSIS OF `SC16_v6_clean_unified` (`report(5)_13.md`)
`SC16_v6_clean_unified` achieved a clean, stable baseline across both scenes (`transverse`: `TEST_PSNR = 34.2494 dB`, `Depth_MSE_raw = 0.023067` Pass, `Depth_MSE_normalized = 0.000291`, `HD95 = 0.569953` Pass, `CH = 0.077087` with `CH_pred_to_GT = 0.026131` and `CH_GT_to_pred = 0.050956`; `sigmoid2`: `TEST_PSNR = 29.1932 dB`, `Fold_RGB_PSNR = 30.4924 dB`).

From the source mapping table in `report(5)_13.md`, four small schedule deviations explain why `transverse` `CH` was `0.077087` (instead of `<= 0.068` as in `v5_refine` `0.0692` and `v6.2` `0.0702` where `CH_pred_to_GT` was `0.0138`) and why `transverse` `TEST_PSNR` / `Fold_RGB_PSNR` can be lifted by another `+0.15 to +0.35 dB`:
1. **`Normalized depth` decayed `.25 -> .005` on `transverse` instead of staying at `.25 constant`:**
   As documented in `report(5)_13.md` (`Normalized depth | Installed main flow: gamma0: .25→.005 at 8k..22k; gamma1: .25 constant`), the installed `gamma1` flow keeps `normalized_depth` at **`.25 constant`** through Step 30,000, whereas `Clean unified` decayed it by 50x (to `.005`), weakening full-frame depth regularization in the second half of training.
2. **`Flatness` was turned OFF before Step 6,000 and `Raw depth` waited until Step 6,000 (after `G3@2k` and `J8@5k` were already built):**
   In `Installed main flow`, `Flatness` (`.001(gamma0)/.0005(gamma1)`) is **always active from Fine Step 1**. Furthermore, in `v6.2` (`CH_pred_to_GT = 0.013801`, `HD95_pred_to_GT = 0.225096`), `raw_depth` was active early (with 400-step reset recovery) so `G3` (`2k`) and `J8` (`5k`) were constructed on a metric-aligned canonical surface.
3. **Step-10,000 `boundary_mask` only damped `Micro`, leaving `U8 Harmonic` and `J8` learned residual logits active on `vis_count < 3` boundary particles, while `EMA` was `0.002` instead of `0.004` and `M2` was `0.01`:**
   Applying the existing Step-10k `boundary_factor` to `U8 Harmonic` and `J8` residual logits (so `vis_count < 3` boundary particles keep smooth `IDW` skinning weights without `U8` oscillation) and gently tightening `E_node + E_canon` (`1.0 + 0.6 * gamma`) directly trims `CH_pred_to_GT` from `0.0261` back to `~0.014` and `HD95_pred_to_GT` from `0.296` to `~0.22`.
4. **Post-10k `gamma1` RGB `MSE` weight was fixed at `3.0` with no fold RGB L1 term:**
   Ramping the `gamma1` `MSE` weight mildly from `3.0` to `5.0` over `10k..30k` and adding a gentle `0.03 * gamma * L_fold_rgb_L1` after 10k improves `transverse` `TEST_PSNR` and `Fold_RGB_PSNR` without over-driving `NodeMLP`.

---

## 2. THE 4 EXACT ADJUSTMENTS FOR `SC16_v6_clean_plus`

Start directly from **`SC16_v6_clean_unified`** (keeping the exact same clean codebase, zero experimental co-motion/visibility-guard modules, one single `gamma_auto`-controlled protocol) and apply ONLY these 4 schedule refinements:

### Adjustment 1: Restore Installed Main-Flow `gamma`-Interpolated `Normalized Depth` (`.25 constant` at `gamma=1`) & Always-Active `Flatness`
1. **Normalized Depth Schedule:**
   Interpolate the `8k..22k` decay by `(1.0 - gamma)` so `gamma=0` decays `.25 -> .005` while `gamma=1` stays at **`.25 constant`** (matching `Installed main flow` in `report(5)_13.md`):
   ```python
   decay_8k_22k = torch.clamp((k - 8000.0) / 14000.0, 0.0, 1.0)
   w_norm_depth = 0.25 - 0.245 * (1.0 - gamma) * decay_8k_22k
   ```
2. **Always-Active `Flatness` (Matching `Installed main flow`):**
   Keep `Flatness` active from Fine Step `1` to `30,000` on both scenes as in `Installed main flow`, rising smoothly from `0.0005` to `0.0008` after `6k..10k` when `gamma ~ 1` to keep 3D Gaussian ellipsoids tightly aligned with the colon wall (reducing ellipsoid sampling scatter in `CH`):
   ```python
   A_6k_10k = clamp((k - 6000.0) / 4000.0, 0.0, 1.0)
   w_flat = (1.0 - gamma) * 0.001 + gamma * (0.0005 + 0.0003 * A_6k_10k)
   ```

---

### Adjustment 2: Early Pre-G3/J8 `Raw Depth` (`v6.2` Schedule) & Slightly Stronger Post-10k `Raw / Tail`
1. **Start `Raw Depth` from Fine Step `1` with 400-Step Opacity-Reset Recovery (as in `v6.2`, which achieved `CH_pred_to_GT = 0.013801` and `CH = 0.070231`):**
   - For Fine Steps `1 .. 6,000`: set base `w_raw = gamma * 0.15`, multiplied by `min(1.0, (k - last_reset_step) / 400.0)` after the Step `3,000` and `6,000` opacity resets. This ensures `G3` (built at Step `2,000`) and `J8` (built at Step `5,000`) are constructed on a metric-depth-aligned surface!
   - For Fine Steps `6,000 .. 10,000`: ramp `w_raw` linearly from `gamma * 0.15` to `gamma * 0.35` (with 400-step recovery after the Step `9,000` opacity reset), and hold `w_raw = gamma * 0.35` from `10,000` to `30,000`.
2. **`Tail Depth` (`90–99%` quantile):**
   - Ramp from `0.0` to `gamma * 0.06` over Steps `6,000 .. 10,000` and hold to `30,000` (nudged from `0.05` to `0.06` to pull `CH_GT_to_pred` down from `0.0509` to `<= 0.044` and `HD95` down to `<= 0.55`).

---

### Adjustment 3: Couple Step-10k `boundary_factor` to `U8 Harmonic` & `J8` Residual Logits + Gentle `SC-16` Stiffness (`1 + 0.6*gamma`)
To reduce `CH_pred_to_GT` from `0.026131` back down to `~0.014` (`HD95_pred_to_GT <= 0.23`) without any zero-pull:
1. **Apply the existing Step-10,000 `boundary_scale` (`(1 - gamma) + gamma * native_factor`, where `native_factor = 0.0` for `vis_count < 3` and `0.15` for `vis_count >= 3` inside `boundary_mask`) not only to `Micro`, but also to:**
   - **The `U8 Harmonic` displacement (`delta_x_harm`)** after Step `10,000` (so `vis_count < 3` boundary particles do not receive extrapolated Fourier oscillations), AND
   - **The learnable `J8` residual logits (`delta_j8_logits`)** after Step `10,000` (`eff_delta_j8_logits = boundary_scale * delta_j8_logits`, so `vis_count < 3` boundary particles smoothly use their clean `J8 IDW` prior weights rather than noisy learned logits).
2. **Gentle `SC-16` Canonical & Node Coherence (`EMA` and `L_M2`):**
   - Interpolate `EMA` anchor update rate: `ema_rate = 0.002 * (1.0 - gamma) + 0.004 * gamma` (so `ema_xyz` tracks the metric surface promptly as in `v6.2`).
   - Gently weight `E_node + E_canon` by `(1.0 + 0.6 * gamma)`:
     ```python
     L_M2 = 0.01 * ((1.0 + 0.6 * gamma) * (E_node + E_canon) + E_micro)
     ```
     (Unlike `v6.8`'s `10x` weight, a mild `1.6x` weight keeps 100% of peristaltic flexibility while tightening neighbor smoothness across `SC-16`).

---

### Adjustment 4: Mild Post-10k RGB `MSE` Ramp (`3.0 -> 5.0`) + Gentle Fold RGB L1 (`0.03 * gamma`) + Installed Node Setup
1. **Geometry Nodes:** Use the **installed main flow's native node setup** (`2000 FPS + 400 importance`, or check if `2000 deterministic FPS` gives higher `sigmoid2` and `transverse` `Fold_RGB_PSNR` — note that in `v6.7` and `v6.11`, `2000 deterministic FPS` gave `sigmoid2` `29.27 - 29.32 dB` and `transverse` `Fold = 29.71 dB`! Use `2000 deterministic FPS` if compatible with main flow, or keep `2400` if required by main flow).
2. **Post-10k `gamma=1` RGB Endpoint:**
   - For $k > 10,000$, let $t = \mathrm{clamp}((k - 10000)/20000, 0, 1)$.
   - At `gamma=0`, RGB weights `(L1, Charb, DSSIM, MSE)` remain `(0, 0.8 - 0.55*t, 0.2, 2.0 + 8.0*t)`.
   - At `gamma=1`, instead of static `(0, 0.8, 0.15, 3.0)`, let `Charb` and `MSE` transition mildly with $t$: `(0, 0.8 - 0.25*t, 0.18, 3.0 + 2.0*t)` (so `MSE` reaches `5.0` at Step 30k), plus a gentle post-10k fold L1 term `0.03 * gamma * A_10k_11k * L_fold_rgb_L1` on the top 10% depth-gradient pixels.

Run fresh seed 0 (`100 coarse + 30,000 fine`) on both `data_transverse` and `c1_sigmoid2_t4_v4`, and report the full evaluation table and comparisons against `SC16_v6_clean_unified` and prior runs.