"""No_gamma relative-depth entry with EndoMapper metadata and native RGB-D initialization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[1]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def install(source):
    import numpy as np
    import baseline.data as data
    from scene import endo_loader as endo
    from scene.dataset_readers import SceneInfo, getNerfppNorm
    from utils.graphics_utils import BasicPointCloud
    from loader_adapter import install as metadata_install
    metadata_install()
    native = data.read_c3vd

    def reader(datadir, mode='monocular'):
        if Path(datadir).resolve() != source:
            return native(datadir, mode)
        assert mode == 'monocular'
        ds = endo.C3VD_Dataset(str(source), mode=mode)
        assert ds.train_idxs[0] == 0
        train, test = ds.format_infos('train'), ds.format_infos('test')
        # This is the unchanged native C3VD first-frame backprojection. The
        # existing multi-frame 200k points3d.ply is deliberately never opened.
        xyz, rgb, normals = ds.get_init_pts()
        assert len(xyz) >= 2000 and np.isfinite(xyz).all() and np.isfinite(rgb).all()
        return SceneInfo(point_cloud=BasicPointCloud(points=xyz, colors=rgb, normals=normals),
            train_cameras=train, test_cameras=test, video_cameras=None,
            nerf_normalization=getNerfppNorm(train), ply_path=None, maxtime=ds.get_maxtime(),
            initialization_audit=dict(source='native C3VD get_init_pts monocular, first TRAIN frame',
                first_frame=0, Gaussian_count=len(xyz), input_PLY_used=False,
                checkpoint_used=False, gt_ply_read=False, backprojection=True,
                metadata_loader=True, depth_is_ground_truth=False, physical_units_verified=False))

    data.read_c3vd = reader

    def guard(event, arguments):
        if event != 'open' or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).absolute()
        if not (path == source or source in path.parents):
            return
        mode = arguments[1] if isinstance(arguments[1], str) else ''
        flags = arguments[2] if isinstance(arguments[2], int) else 0
        if any(c in mode for c in 'wax+') or (flags & os.O_ACCMODE):
            raise RuntimeError('EndoMapper inputs are read-only: ' + str(path))
        if path.suffix.lower() == '.ply':
            raise RuntimeError('Native monocular run must not read input PLY: ' + str(path))

    sys.addaudithook(guard)


def validate(source, dest):
    import numpy as np
    from PIL import Image
    from scene.endo_loader import C3VD_Dataset
    meta = json.loads((source / 'dataset.json').read_text())
    assert meta['status'] == 'ready' and not meta['depth_is_ground_truth']
    ds = C3VD_Dataset(str(source), mode='monocular')
    assert ds.train_idxs == [r['index'] for r in meta['frames'] if r['split'] == 'train']
    assert ds.test_idxs == [r['index'] for r in meta['frames'] if r['split'] == 'test']
    assert np.allclose([ds.fx, ds.fy, ds.cx, ds.cy], [meta[k] for k in ('fx','fy','cx','cy')])
    assert np.allclose(ds.image_times, [r['time_normalized'] for r in meta['frames']])
    for i, row in enumerate(meta['frames']):
        assert Path(ds.image_paths[i]).name == row['file_name']
        depth = np.load(ds.depth_paths[i])
        assert depth.dtype == np.float32 and depth.shape == (meta['height'],meta['width'])
        assert np.isfinite(depth).all() and (depth > 0).any()
        with Image.open(ds.image_paths[i]) as im:
            assert im.size == (meta['width'],meta['height'])
    xyz, rgb, normals = ds.get_init_pts()
    color, depth, mask = ds.get_color_depth_mask(0, mode='monocular')
    assert len(xyz) == int(mask.sum()) and np.isfinite(xyz).all() and np.isfinite(rgb).all()
    # Independent backprojection audit in the native centered pinhole convention.
    yy, xx = np.indices(depth.shape)
    camera = np.stack(((xx-meta['width']/2)/ds.fx*depth,
                       (yy-meta['height']/2)/ds.fy*depth, depth), -1)[mask]
    poses = np.loadtxt(source/'pose.txt', delimiter=',').reshape(-1,4,4).transpose(0,2,1)
    expected = camera @ poses[0,:3,:3].T + poses[0,:3,3]
    np.testing.assert_allclose(xyz, expected, rtol=1e-6, atol=1e-6)
    write(dest, dict(pass_=True, scene=source.name, frames=len(meta['frames']),
        TRAIN=len(ds.train_idxs), TEST=len(ds.test_idxs), initial_Gaussians=len(xyz),
        input_PLY_used=False, native_first_TRAIN_backprojection=True,
        metadata_camera_split_time=True, all_depths_validated=True, depth_is_ground_truth=False,
        initial_xyz_sha256=hashlib.sha256(xyz.tobytes()).hexdigest()))
    print(dest.read_text(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['validate','train','cold','metrics','render'])
    p.add_argument('-s', type=Path, required=True)
    p.add_argument('-m', type=Path, required=True)
    p.add_argument('--iteration',type=int,default=30000)
    a = p.parse_args()
    source, model = a.s.resolve(), a.m.resolve()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    install(source)
    if a.phase == 'validate':
        validate(source, model)
        return
    iteration = a.iteration
    if a.phase == 'cold':
        entry = 'scripts/preflight_sc16.py'
        args = ['--run-dir',str(model),'--dataset',str(source),'--iteration',str(iteration),
                '--output',str(model/('cold_reload_'+str(iteration)+'.json')),'--cold-only']
    else:
        entry = dict(train='train.py',metrics='metrics.py',render='render.py')[a.phase]
        args = ['-s',str(source),'-m',str(model)]
        if a.phase == 'train':
            args += ['--seed','0','--save_iterations','1000','30000']
        else:
            args += ['--iteration',str(iteration)]
            if a.phase == 'metrics':
                args += ['--tag','no_gamma_relative']
            else:
                args += ['--skip_video']
    sys.argv = [str(REPO/entry),*args]
    runpy.run_path(str(REPO/entry), run_name='__main__')


if __name__ == '__main__':
    main()
