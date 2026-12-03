# Training and outputs

## Standard pipeline

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh /absolute/dataset /absolute/new_output
```

The wrapper activates Conda, verifies packaged source and runs train → checkpoint verification at 1,000 / 30,000 → full TEST metrics → TRAIN/TEST render. It rejects an existing output directory. One scene per GPU is recommended; separate processes can run on distinct GPUs.

The supported entry point is `tools/entry.py`, which installs the selected dataset adapter for every phase. Using raw `train.py`, `metrics.py` or `render.py` bypasses those adapters and can produce different dataset initialization/splits.

```bash
source activate.sh
python -B tools/entry.py --help
python -B tools/entry.py train -s /absolute/dataset -m /absolute/new_output
python -B tools/entry.py cold -s /absolute/dataset -m /absolute/output --iteration 1000
python -B tools/entry.py cold -s /absolute/dataset -m /absolute/output --iteration 30000
python -B tools/entry.py metrics -s /absolute/dataset -m /absolute/output --iteration 30000
python -B tools/entry.py render -s /absolute/dataset -m /absolute/output --iteration 30000 --skip_train
```

Metrics and render phases create new directories and reject an existing destination. Select another output copy if you need to preserve multiple exports. Checkpoints store model and optimizer state for exact verification; a resume-training CLI is not exposed.

## Schedule

| Fine step | Operation |
|---|---|
| Before fine |100 coarse Adam updates; initialize2,000 geometry / 2,000 appearance nodes and fixed Gaussian surface graph |
|1 onward | Full appearance network, canonical EMA anchoring and structural losses |
|2,000 | Install surface-derived node message passing and minimally repair incompatible geometry K4 supports |
|5,000 | Create graph-connected eight-node supports and learn blending logits; prior transition ends at6,000 |
|6,000–10,000 | Ramp bounded micro displacement |
|10,000 | Select feasible harmonic controllers from frozen TRAIN statistics;500-step activation/handshake |
|30,000 | Final checkpoint and completion audit |

The model uses a unified relative-depth objective, EMA rate 0.002, full 96-channel appearance trunk, and fixed structural coefficients. RGB Charbonnier/MSE weights transition continuously during fine 10k–30k. No opacity reset/restore or boundary damping is applied. `configs/colongraph.json` contains shared network/optimizer settings; continuous loss schedules are defined in `baseline/unified.py`. The Python package name is an implementation detail.

## Artifacts

`fine_state_1000.pth` and `fine_state_30000.pth` contain exact canonical tensors, optimizer moments, frame-sampler state, graph/EMA data and RNG state. Their matching `point_cloud/iteration_*` directories are required to load them. Keep the complete run directory, including `cfg_args`, `setup/`, graphs and statistics, when moving a checkpoint.

Internal serialization identifiers are retained for compatibility with existing checkpoints; they do not select a different model or protocol. The package preserves the tested training mathematics.

`status.json` reports training state. `training_metrics.jsonl` contains losses, `camera_sequence.jsonl` records sampled TRAIN cameras, `runtime.json` records timing/memory, and `protocol.json` records active settings. `setup/` contains topology and initialization audits; these are not extra model snapshots.

Rendering writes RGB PNGs, depth visualizations, raw depth NPY arrays, MP4 summaries and camera manifests under `train/ours_<iteration>` and `test/ours_<iteration>`. `--skip_video` in the internal renderer excludes the additional camera-sequence export; RGB/depth videos inside an exported split are still generated. Optional `render --lookat` also exports available/generated look-at trajectories.

## Diagnostics

The training entry point enforces the complete 100-coarse/30,000-fine protocol. Check installation with `scripts/check_environment.py`, dataset structure with `tools/entry.py validate`, and saved model/optimizer state with `tools/entry.py cold`. `metrics --max_frames 2` evaluates a partial subset for debugging and labels the summary partial; FPS still follows its own whole-TEST benchmark. `render --max_frames 2 --skip_train` exports a short TEST probe. Use new output paths and retain diagnostic labels.
