# Installation

Use Linux with an NVIDIA GPU, a compatible driver, Miniconda and a CUDA compiler. The tested environment is Python 3.9.23, PyTorch 2.6.0+cu126 and CUDA 12.6 on RTX A4000 GPUs. Dependencies are pinned in `requirements.txt`; `docs/tested_environment.json` records the tested versions.

```bash
conda env create -f environment.yml
conda activate colongraph
bash scripts/install.sh
python -B scripts/check_environment.py
```

`environment.yml` installs the CUDA 12.6 toolkit and GCC/G++ 12 toolchain. The installer then installs Python dependencies and builds `submodules/diff-gaussian-rasterization-radegs` and `submodules/simple-knn`. All source and GLM headers are bundled. Compiled binaries are specific to the target environment and are not included in the package.

`activate.sh` uses `COLONGRAPH_CONDA_PREFIX` when set. Otherwise it prefers an adjacent project Conda `.env`, then the active Conda environment, then the environment named `colongraph`. It configures include/library paths and conservative CPU thread counts. Set `COLONGRAPH_CONDA_BASE` if the Conda initialization script is installed at a nonstandard location.

If compilation fails, check `nvcc --version`, `which nvcc`, the active `CONDA_PREFIX`, and driver compatibility with CUDA 12.6. PyTorch and the extension toolkit must be compatible. A CUDA runtime wheel alone does not provide the compiler. On a GPU architecture newer than the tested hardware, a newer supported toolkit/PyTorch build may be necessary; such a setup has not been verified here.

LPIPS evaluation loads the AlexNet and VGG models through the `lpips` dependency. Model weights may be downloaded on first use and must be available in the local cache for offline evaluation. They are not included with this repository.

Run `python -B scripts/check_environment.py --strict-versions` to require the recorded package versions. The default reports version differences while still checking CUDA computation and extension imports.

## Source archive

Maintainers can create a reproducible source-only archive after verifying the checked-in manifest:

```bash
python -B scripts/package_release.py --output /absolute/ColonGraph-source.tar.gz
cd /absolute
sha256sum -c ColonGraph-source.tar.gz.sha256
```

Run the checksum command in the archive directory, or supply its path from there. The archive contains a top-level `ColonGraph/` directory and all manifest-listed files. It excludes generated outputs, data, environments and compiled binaries. After intentional source edits, refresh the manifest with `python -B scripts/build_source_manifest.py`, review the changes, and commit both source and manifest.
