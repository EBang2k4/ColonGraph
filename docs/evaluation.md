# Evaluation conventions

Run `python -B tools/entry.py metrics -s /dataset -m /run --iteration 30000`. Dataset adapters must match training. Evaluation reloads the checkpoint and checks that model, optimizer and harmonic state remain unchanged. Standard results use all supplied TEST frames; TRAIN PSNR is reported separately.

## RGB and fold regions

RGB is clamped to[0,1], rounded to 8-bit and converted back to float before PSNR, SSIM and LPIPS computation. LPIPS_A and LPIPS_V denote AlexNet/VGG. The helper receives[0,1] images and performs model normalization. Metrics are averaged per frame.

Fold_RGB_PSNR uses the top 10% of valid pixels ranked by adjacent absolute target-depth gradient; ties use stable pixel IDs. The exact masks and their hashes are saved with the result. A depth prior defines these regions for real sequences; it is not an anatomical fold annotation.

## Depth

Valid target pixels are finite, positive and below1e9. DynamicColon additionally applies TEST image alpha. Predicted and target depths are independently divided by their maximum valid value with denominator floor1e-6 and clamped to[0,1]. `Depth_MSE_normalized` and normalized fold RMSE use these values. This normalization removes multiplicative scale, not additive drift.

DynamicColon reports `Depth_MSE_raw` and `Fold_Depth_RMSE` in native coordinates. For C3VD/EndoMapper, raw prior errors are labeled `Prior_Depth_MSE_raw` and `Prior_Fold_Depth_RMSE`; estimated prior depth is not metric GT.

## Point-cloud geometry

Only DynamicColon has the supplied per-frame GT PLY evaluation. Predicted points are sampled from transformed Gaussians with the native opacity-derived1–10 samples/particle, scale clamp and deterministic per-frame generator seed1729+frame. Per-frame GT PLY index follows the supplied TEST ordering. Given nearest-neighbor distances a (prediction→GT) and b (GT→prediction):

- `CH = mean(a²)+mean(b²)`.
- `HD95 = max(quantile 95(a), quantile 95(b))`.
- Directional CH and HD95 are reported separately.

Each quantity is then averaged across TEST frames. Native scene coordinates are retained; conversion to physical millimeters has not been verified. No registration/rescaling is fitted during evaluation.

## Throughput, memory and wall time

FPS uses 10 warmups followed by every TEST camera, synchronized before/after each render. `FPS` uses wall time and `CUDA_FPS` uses CUDA events. The timed render excludes file writes, LPIPS and geometry calculations. Camera/model tensors are already loaded; this is renderer throughput rather than an end-to-end video ingestion benchmark.

`peak_VRAM_MiB` is training PyTorch peak allocated memory; inference peak is reported separately. Reserved memory and CUDA process/desktop memory are different quantities. `training_wall_seconds` includes graph setup, required audits and the requested checkpoint saves, unlike a timing run that removes I/O. Avoid comparing it with a different timing scope.

## Result files

`evaluation/iteration_30000_colongraph/summary.json` stores scene averages, full/partial status, checkpoint hash and timing metadata. `per_view.jsonl` stores TEST frame metrics, `train_per_view.jsonl` stores TRAIN PSNR, `timing.json` stores per-camera throughput and `fold_masks.json` describes masks. Training output directories are never used as substitutes for held-out evaluation.
