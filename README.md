# ColonGraph — SC16 Plus NoGamma

Frozen baseline **`SC16_no_gamma_relative_v1`**, derived from `SC16_v6_clean_plus` and used for six completed EndoMapper/DynamicColon runs. This branch contains the original NoGamma training mathematics, separate from the later seven-mode surface ablation.

## Protocol

- Fresh seed0: **100 coarse +30,000 fine Adam updates**, preserving canonical Adam moments at the handoff.
- **2,000 FPS geometry nodes +2,000 fixed appearance nodes**; no extra400 importance nodes.
- Fixed PCA48-candidate/PCA16-normal SC16 after coarse; G3 at fine2k; graph-connected **spatial-prior J8** at5k; native TRAIN-selected U8 at10k (1..150 feasible controllers).
- Full `37 →96 →96` Tri-Head; Micro cap `.003*a`, ramp6k..10k, visibility reliability `.25+.75*v_norm`.
- No gamma calibration, last32-channel gate, boundary scan/damping, opacity reset/restore/floor, EyeLight or CovTransport.
- Fine M2 `.01*(E_node+E_micro+E_canon)`, **EMA `.002` after Adam**.
- Depth: `.25*L1` between independently max-normalized valid prediction/target depths, denominator floor `1e-6`. **No raw-depth or tail-depth loss.**
- RGB Charbonnier `.8→.4`, D-SSIM `.2`, MSE `2→5` over10k..30k; fold RGB `.03`, flatness `.0008` schedules retained.
- Sampling after2k: 75% uniform +25% residual. Only **Fine1000 and Fine30000** model snapshots, plus required graph/statistics artifacts.

See [NO_GAMMA.md](NO_GAMMA.md), [active configuration](configs/sc16_no_gamma.json), [trainer](baseline/training.py) and [loss/schedules](baseline/unified.py). Historical clean_plus documents under `docs/` describe the parent baseline. The parent README is archived at [docs/legacy/CLEAN_PLUS_README.md](docs/legacy/CLEAN_PLUS_README.md).

## Install with Miniconda

```bash
git clone --branch baseline/sc16-plus-nogamma https://github.com/EBang2k4/ColonGraph.git
cd ColonGraph
conda env create -f environment.yml
conda activate colongraph_sc16
bash scripts/install.sh
```

Tested environment: Python3.9, PyTorch2.6.0+cu126, CUDA toolkit12.6. CUDA extensions and GLM headers are vendored as source and must be compiled on the target machine. This branch needs no Git submodule download. Select an existing Conda environment using `COLONGRAPH_CONDA_PREFIX=/absolute/conda/environment`. `docs/environment/` records historical provenance, including machine-specific paths; use the commands above for installation.

## Run

```bash
# Prepared EndoMapper: dataset.json + pose.txt + color/ + depth/
CUDA_VISIBLE_DEVICES=0 bash run.sh /absolute/endomapper/scene /absolute/new_output

# DynamicColon benchmark: GT PLY initialization, TRAIN160 / supplied TEST200
CUDA_VISIBLE_DEVICES=1 bash run.sh /absolute/DynamicColon/data_transverse /absolute/new_output

# Native C3VDv2: pose.txt + color/ + depth/, optional input points3d.ply
CUDA_VISIBLE_DEVICES=0 bash run.sh /absolute/coloncrafter/c1_sigmoid2_t4_v4 /absolute/new_output
```

Use a new output directory, at most one scene per GPU. The wrapper verifies source, trains, cold-reloads both saved checkpoints, evaluates full TEST and exports TRAIN/TEST renders. Metrics: `evaluation/iteration_30000_no_gamma_relative/summary.json`; progress: `status.json`.

Portable dataset adapters are included under `tools/`:

- **EndoMapper:** intrinsics/splits/time from prepared `dataset.json`; native first TRAIN RGB-D backprojection. Input PLY files are not read. Estimated depth is a prior, not metric GT. Dataset preparation and prior-depth generation remain external.
- **DynamicColon:** all vertices of `ply/pc_0001.ply` initialize Gaussians. Root TRAIN160; native holdout40 excluded; separately supplied TEST200. Per-frame GT PLY is evaluation-only. The adapter enforces the200-frame benchmark structure.
- **C3VDv2:** unchanged native loader and every8th holdout convention; uses dataset `points3d.ply` if available, otherwise monocular backprojection.

Individual phases:

```bash
source activate.sh
python -B tools/entry.py validate -s /absolute/dataset -m /absolute/input_validation.json
python -B tools/entry.py train -s /absolute/dataset -m /absolute/new_output
python -B tools/entry.py cold -s /absolute/dataset -m /absolute/output --iteration 1000
python -B tools/entry.py cold -s /absolute/dataset -m /absolute/output --iteration 30000
python -B tools/entry.py metrics -s /absolute/dataset -m /absolute/output
python -B tools/entry.py render -s /absolute/dataset -m /absolute/output
```

Optional `train --smoke` compresses fine milestones into12 updates; this is a plumbing check, not a30k quality benchmark. `metrics --max_frames N` marks a partial metric probe. Standard `run.sh` always executes the full protocol.

## Verification and results

```bash
source activate.sh
python -B scripts/verify_source.py
python -B -m unittest discover -s tests_no_gamma -v
```

[Provenance](docs/NOGAMMA_PROVENANCE.json) records the original frozen source hashes. Model, loss, schedule, topology, optimizer and checkpoint code are unchanged. Packaging only updates documentation, metadata, wrappers and adapter checkout paths. [Six-scene metrics](docs/no_gamma_results.json) are from historical completed runs, not fresh training during publication.

EndoMapper depth errors use a monocular prior. DynamicColon geometry is measured in native dataset coordinates; conversion to millimeters is not verified. Training time includes graph setup and requested saves. Datasets, checkpoints, rendered images, Conda environments and compiled CUDA binaries are not included.

## License

Keep the root [LICENSE](LICENSE) and dependency notices. Gaussian-rasterization and simple-knn licensing is supplied in their respective `submodules/` directories and retains upstream terms. This source package grants no additional dataset or model-weight rights.
