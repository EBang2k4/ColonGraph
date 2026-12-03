# ColonGraph

**Surface-aware graph-guided Gaussian splatting for dynamic colonoscopy reconstruction.**

ColonGraph represents a dynamic scene with canonical 3D Gaussians controlled by a sparse deformation graph. Surface-aware neighborhoods encourage coherent motion along the colon wall, while learned node blending, harmonic motion and a shared appearance–micro network recover local deformation and time-varying color.

## Overview

- **Sparse geometry control:** 2,000 control nodes predict translation, rotation and scale with a shared position–time MLP.
- **Surface-aware motion:** a fixed 16-neighbor Gaussian graph supports structural regularization; graph message passing refines node translations.
- **Learned blending:** each Gaussian starts with four control nodes and expands to eight graph-connected nodes with trainable blending weights.
- **Appearance and local detail:** a shared 96-channel network predicts RGB gain, RGB bias and bounded micro displacement. A separate fixed graph contains 2,000 appearance nodes.
- **Unified optimization:** relative-depth supervision and continuous schedules are shared across supported datasets.

## Installation

### Clone the repository

```bash
git clone https://github.com/EBang2k4/ColonGraph.git
cd ColonGraph
```

### Create the environment

The tested setup uses **Linux, Miniconda, Python 3.9, PyTorch 2.6.0 and CUDA 12.6**. An NVIDIA GPU and CUDA compiler are required.

```bash
conda env create -f environment.yml
conda activate colongraph
bash scripts/install.sh
```

The installer builds the bundled [RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS) rasterizer and `simple-knn` extensions. Their source and GLM headers are included; a recursive clone is unnecessary.

Check the installation:

```bash
python -B scripts/check_environment.py
```

For an existing Conda environment, activate it first or set `COLONGRAPH_CONDA_PREFIX` to its absolute path. See [installation notes](docs/installation.md) for CUDA/compiler troubleshooting.

## Data preparation

ColonGraph supports **C3VDv2, DynamicColon and prepared EndoMapper sequences**. The C3VDv2/DynamicColon data used by ColonSplat is available on [Zenodo](https://zenodo.org/records/18763383). Download the datasets separately and follow their license terms.

```text
datasets/
├── C3VDv2/<scene>/
│   ├── color/
│   ├── depth/
│   ├── pose.txt
│   └── points3d.ply          # optional initialization cloud
├── DynamicColon/<scene>/
│   ├── img/
│   ├── depth/
│   ├── ply/pc_0001.ply ...
│   ├── transforms.json
│   └── test/
│       ├── img/
│       ├── depth/
│       └── transforms.json
└── EndoMapper/<scene>/
    ├── color/
    ├── depth/
    ├── pose.txt
    └── dataset.json
```

The entry point selects the appropriate adapter from the input files:

| Dataset | Initialization | Evaluation split |
|---|---|---|
| C3VDv2 | Supplied input cloud, or native first-frame RGB-D backprojection | Native every-eighth holdout convention |
| DynamicColon | All vertices from the first supplied GT PLY | Root TRAIN160; separate TEST200 |
| EndoMapper | First TRAIN RGB-D backprojection using prepared camera metadata | TRAIN/TEST assignments in `dataset.json` |

EndoMapper requires calibrated, rectified images, camera poses and prepared depth priors; raw recordings cannot be passed directly to training. See [dataset formats](docs/datasets.md) for the exact conventions, validation commands and initialization details.

## Training, evaluation and rendering

Run the complete pipeline with a new output directory:

```bash
# C3VDv2
CUDA_VISIBLE_DEVICES=0 bash run.sh \
    datasets/C3VDv2/c1_sigmoid2_t4_v4 outputs/c1_sigmoid2

# DynamicColon
CUDA_VISIBLE_DEVICES=0 bash run.sh \
    datasets/DynamicColon/data_transverse outputs/transverse

# Prepared EndoMapper
CUDA_VISIBLE_DEVICES=0 bash run.sh \
    datasets/EndoMapper/seq033_cluster07 outputs/seq033
```

Each command trains from scratch with **seed 0, 100 coarse steps and 30,000 fine steps**, verifies both saved checkpoints, computes full TEST metrics and exports TRAIN/TEST RGB/depth renderings. Use one scene per GPU. Existing output directories are rejected to prevent accidental replacement.

The shared settings are in [configs/colongraph.json](configs/colongraph.json). Checkpoints are saved at fine steps **1,000 and 30,000**; graph and initialization statistics are saved separately.

To run individual phases:

```bash
source activate.sh

python -B tools/entry.py train \
    -s datasets/DynamicColon/data_transverse -m outputs/transverse

python -B tools/entry.py cold \
    -s datasets/DynamicColon/data_transverse -m outputs/transverse --iteration 30000

python -B tools/entry.py metrics \
    -s datasets/DynamicColon/data_transverse -m outputs/transverse --iteration 30000

python -B tools/entry.py render \
    -s datasets/DynamicColon/data_transverse -m outputs/transverse --iteration 30000
```

Always use `tools/entry.py` for dataset-aware commands, including checkpoint evaluation. Use `render --skip_train` to export TEST only. Additional controls are described in [training and outputs](docs/training.md).

## Outputs and evaluation

```text
outputs/<scene>/
├── fine_state_1000.pth
├── fine_state_30000.pth
├── point_cloud/
├── setup/
├── status.json
├── runtime.json
├── evaluation/iteration_30000_colongraph/
│   ├── summary.json
│   ├── per_view.jsonl
│   └── timing.json
├── train/ours_30000/
└── test/ours_30000/
```

Evaluation reports PSNR, fold-region PSNR, SSIM, AlexNet/VGG LPIPS, normalized depth error, fold depth error, TRAIN PSNR, rendering FPS and peak allocated GPU memory. DynamicColon additionally reports raw depth MSE, Chamfer distance and directional HD95.

Depth priors for real sequences are not metric ground truth. DynamicColon geometry is reported in native scene coordinates. See [evaluation conventions](docs/evaluation.md) for masks, metric definitions and timing scope.

## Validation

```bash
source activate.sh
python -B scripts/verify_source.py
python -B -m unittest discover -s tests -v
```

The package includes a source checksum manifest and tests for surface graphs, graph message passing, learned blending, relative-depth supervision and motion schedules. Checkpoint verification restores model and optimizer state and checks finite TRAIN/TEST renders.

## Acknowledgements

This implementation builds on publicly available work from [ColonSplat](https://github.com/wMito/ColonSplat), [RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). We thank their authors and the dataset providers. Please cite the corresponding publications when using their methods or data.

## License

See [LICENSE](LICENSE). Bundled third-party components retain their own license terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Datasets, pretrained weights, experiment outputs and Conda environments are distributed separately.
