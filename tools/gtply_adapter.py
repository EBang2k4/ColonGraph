"""GT-PLY initialization and matched ColonSplat splits for no_gamma; no loss/schedule changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CONTEXT = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def install(data, out, training=False):
    import numpy as np
    import torch
    import baseline.common as common
    import baseline.data as data_module
    import baseline.checkpoint as checkpoint
    import baseline.training as train_module
    from scene import dataset_readers, endo_loader

    data, out = Path(data).resolve(), Path(out).resolve()
    initial_ply = data / 'ply/pc_0001.ply'
    assert initial_ply.is_file() and (data / 'test/transforms.json').is_file()
    CONTEXT.update(data=data, out=out, initial_ply=initial_ply,
                   initial_sha256=sha(initial_ply), training=training, GT_reads=[])
    native_dataset = data_module.NativeDataset

    class MatchedSplitDataset(native_dataset):
        def __init__(self, datadir, downsample=1., test_every=5):
            super().__init__(datadir, downsample=downsample, test_every=test_every)
            root_cameras = list(self.all_cams)
            native_train = list(self.train_idxs)
            native_holdout = list(self.test_idxs)
            supplied = self.readCamerasFromTransforms(str(Path(datadir) / 'test'), 'transforms.json', False)
            assert len(root_cameras) == len(supplied) == 200
            assert len(native_train) == 160 and len(native_holdout) == 40
            for i, cam in enumerate(root_cameras):
                cam.source_split = 'TRAIN' if i in native_train else 'NATIVE_HOLDOUT'
                cam.source_dataset = str(datadir)
            for j, cam in enumerate(supplied):
                cam.original_image_name = cam.image_name
                cam.uid = len(root_cameras) + j
                cam.image_name = 'test__' + cam.image_name
                cam.source_split = 'TEST'
                cam.source_dataset = str(Path(datadir) / 'test')
            self.all_cams = root_cameras + supplied
            self.train_idxs = native_train
            self.test_idxs = list(range(len(root_cameras), len(self.all_cams)))
            self.video_idxs = list(range(len(self.all_cams)))
            CONTEXT['split'] = dict(TRAIN=160, TEST=200, native_holdout=40,
                TRAIN_names=[root_cameras[i].image_name for i in native_train],
                native_holdout_names=[root_cameras[i].image_name for i in native_holdout],
                supplied_TEST_names=[c.original_image_name for c in supplied])

    def configure(path):
        assert Path(path).resolve() == data
        endo_loader.ColonSplat_Dataset = MatchedSplitDataset
        return False

    original_configuration = common.configuration

    def configuration(path, target):
        c, groups = original_configuration(path, target)
        c.dynamic_point_initialization = 'provided_ply'
        return c, groups

    original_reader = dataset_readers.readColonSplatInfo

    def reader(datadir, load_plys=False, point_initialization='provided_ply', init_pts=200000):
        assert Path(datadir).resolve() == data and point_initialization == 'provided_ply'
        # Only initialization geometry enters training; per-frame GT clouds are
        # read later by the independent post-training geometry evaluator.
        info = original_reader(datadir, load_plys=False, point_initialization='provided_ply', init_pts=init_pts)
        assert info.gt_plys is None
        if training:
            CONTEXT['initial_xyz'] = np.asarray(info.point_cloud.points).copy()
        return info

    def protect_inputs(path, target):
        assert Path(path).resolve() == data and Path(target).resolve() == out

        def guard(event, args):
            if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
                return
            p = Path(os.fsdecode(args[0])).resolve()
            mode = args[1] if isinstance(args[1], str) else ''
            flags = args[2] if isinstance(args[2], int) else 0
            writing = any(c in mode for c in 'wax+') or bool(flags & os.O_ACCMODE)
            if p == data or data in p.parents:
                if writing:
                    raise RuntimeError('Dataset is read-only: ' + str(p))
                if (data / 'ply') in p.parents and p.suffix.lower() == '.ply':
                    if p != initial_ply:
                        raise RuntimeError('Training permits only the authorized initialization GT PLY: ' + str(p))
                    CONTEXT['GT_reads'].append(str(p))
            if p == out or out in p.parents:
                return
            if p.suffix.lower() in {'.pth', '.pt', '.ckpt'}:
                raise RuntimeError('Fresh training forbids external model checkpoints: ' + str(p))
            if '/output/experiments/' in str(p) or any(x.startswith('ColonGraph-stage') or x in ('ColonGraph-texture', 'ColonGraph_M2_checkpoint_archive') for x in p.parts):
                raise RuntimeError('Old experiment dependency: ' + str(p))
        sys.addaudithook(guard)

    native_scene = train_module.Scene

    class AuditedScene(native_scene):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            xyz = self.gaussians._xyz.detach().cpu().numpy()
            assert np.array_equal(xyz, CONTEXT['initial_xyz'])
            assert len(self.getTrainCameras()) == 160 and len(self.getTestCameras()) == 200
            assert CONTEXT['GT_reads'] and set(CONTEXT['GT_reads']) == {str(initial_ply)}
            common.write(out / 'dataset_initialization.json', dict(
                source=str(initial_ply), sha256=CONTEXT['initial_sha256'],
                Gaussian_count=len(xyz), all_vertices=True, xyz_bitwise_equal=True,
                GT_PLY_initialization=True, GT_PLY_loss=False, checkpoint_used=False,
                initialization_GT_reads=CONTEXT['GT_reads'], split=CONTEXT['split']))
            del CONTEXT['initial_xyz']

    native_write = train_module.write

    def write(path, value):
        name = Path(path).name
        if name == 'protocol.json':
            value = dict(value, GT_PLY_training=True, GT_PLY_initialization=True, GT_PLY_loss=False,
                         initialization='All vertices from ply/pc_0001.ply',
                         train_split='ColonSplat root indices (i-1)%5 != 0: 160 frames',
                         test_split='All 200 separately supplied test/transforms.json frames',
                         adapter=str(Path(__file__).resolve()), adapter_sha256=sha(__file__),
                         model_training_loop_unchanged=True,
                         source_protocol='SC16_no_gamma_relative_v1')
        if name == 'runtime.json':
            value = dict(value,
                training_seconds=value['training_wall_seconds'],
                training_minutes=value['training_wall_seconds'] / 60,
                fine_training_seconds=value['training_wall_seconds'] - value['coarse_seconds'],
                peak_torch_allocated_MiB=value['peak_VRAM_MiB'],
                peak_torch_reserved_MiB=value['peak_reserved_MiB'],
                GT_PLY_initialization=True)
        return native_write(path, value)

    common.configuration = checkpoint.configuration = train_module.configuration = configuration
    data_module.configure = checkpoint.configure = train_module.configure_data = configure
    dataset_readers.sceneLoadTypeCallbacks['colonsplat'] = reader
    if training:
        train_module.protect_inputs = protect_inputs
        train_module.Scene = AuditedScene
        train_module.write = write
        import baseline.selector as selector
        native_select = selector.select

        def observed_select(*args, **kwargs):
            proposals, audit = native_select(*args, **kwargs)
            common.write(out / 'setup/harmonic_selector_attempt.json', audit)
            return proposals, audit
        selector.select = observed_select
    return train_module
