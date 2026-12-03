# Dataset formats

All adapters share the same model, loss and optimization schedules. Camera format, split selection and initialization are dataset-specific. Supply an existing dataset directory; training does not prepare raw recordings or generate monocular depth.

## C3VDv2

Required: `pose.txt`, `color/` and `depth/`. The native loader sorts PNG/NPY/TIFF filenames and requires matching image/depth/pose counts. Each pose row contains 16 comma-separated values and is reshaped/transposed using the native convention. Native camera parameters are fx 401.1595, fy 400.9425, cx 334.143, cy 273.8665 at 675×540. The native PNG/TIFF depth conversion uses division by 2.55.

The held-out indices are those satisfying `(i-1)%8==0` for zero-based index `i`; all other indices are TRAIN. The input `points3d.ply` is accepted if present. Otherwise the native monocular first-frame backprojection creates the initialization cloud. The initial cloud must accommodate 2,000 control nodes and the48-candidate Gaussian neighborhood.

```bash
python -B tools/entry.py validate -s datasets/C3VDv2/scene -m /tmp/c3vd_validation.json
```

For native C3VD this is a structural check printed to stdout; it does not create a JSON report. Full camera/depth consistency is checked by the loader when training starts. The C3VD path retains the native fixed camera/depth convention; use a metadata adapter rather than changing intrinsics for unrelated real sequences.

## DynamicColon

Required layout:

```text
scene/
├── transforms.json
├── img/r_0001.png ... r_0200.png
├── depth/depth_0001.npy ...
├── ply/pc_0001.ply ... pc_0200.ply
└── test/
    ├── transforms.json
    ├── img/r_0001.png ... r_0200.png
    └── depth/depth_0001.npy ...
```

Both transform files contain `camera_angle_x` and 200 `frames`. Each frame supplies `file_path`, `depth_path`, `transform_matrix` and the native time convention. Paths are relative to the corresponding root or `test/` directory. Depth arrays must match image dimensions and contain finite positive values. TEST images use RGBA; alpha excludes invalid pixels during depth evaluation. Keep the original camera transforms, coordinate scale and PLY/frame ordering.

Training uses root indices where `(i-1)%5!=0`:160 frames. The native root holdout 40 is excluded. Evaluation uses all 200 separately supplied TEST frames. Initialization reads **all vertices of `ply/pc_0001.ply`**, matching the supplied benchmark initialization. The other per-frame GT PLY files are only read by post-training CH/HD95 evaluation. No point-cloud matching loss is used during training.

```bash
python -B tools/entry.py validate -s datasets/DynamicColon/scene -m /tmp/dynamic_validation.json
```

This validates200-frame structure, image/depth dimensions, finite poses/depths, PLY indexing and the initialization cloud. TRAIN must not include TEST cameras. The adapter rejects structures that do not match this benchmark split.

## Prepared EndoMapper

Required: `pose.txt`, `color/`, `depth/` and `dataset.json`. Images must already be rectified/calibrated; depth is an estimated prior stored as float32 NPY arrays at image resolution. Metadata schema is `endomapper_c3vd_v1` with `status: ready` and `depth_is_ground_truth: false`.

Metadata supplies width, height, fx, fy, cx, cy and frame records. The renderer expects centered principal point: `cx=width/2`, `cy=height/2`. Each frame record includes `index`, `file_name`, `original_file_name`, `split` (`train` or `test`) and `time_normalized`. Indices, filenames, poses and depth order must agree.

The adapter reads splits, intrinsics and time from metadata. It runs the native first TRAIN RGB-D backprojection and deliberately ignores any dataset PLY. The first TRAIN index must be 0. Dataset files remain read-only. Do not apply the C3VD fixed intrinsics to an EndoMapper recording.

```bash
python -B tools/entry.py validate -s datasets/EndoMapper/scene -m /tmp/endomapper_validation.json
```

This validates split/time/intrinsic consistency, image/depth dimensions and an independent first-frame backprojection. Preparing poses, rectification and depth priors from raw EndoMapper recordings is outside this package.
