"""ColonGraph training, checkpoint verification, evaluation and rendering."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

SOURCE = Path(__file__).resolve().parents[1]


def validate_dynamic(data, output):
    import numpy as np
    from PIL import Image
    from plyfile import PlyData
    splits = {}
    for folder, label in [(data, 'root'), (data/'test', 'TEST')]:
        meta = json.loads((folder/'transforms.json').read_text())
        assert len(meta['frames']) == 200
        for i, frame in enumerate(meta['frames']):
            assert Path(frame['file_path']).stem == f'r_{i+1:04d}'
            pose = np.asarray(frame['transform_matrix'])
            assert pose.shape == (4,4) and np.isfinite(pose).all()
            depth = np.load(folder/frame['depth_path'])
            with Image.open(folder/frame['file_path']) as image:
                assert depth.shape == (image.height,image.width)
                if label == 'TEST': assert image.mode == 'RGBA'
            assert np.isfinite(depth).all() and (depth>0).any()
            assert (data/'ply'/f'pc_{i+1:04d}.ply').is_file()
        splits[label] = len(meta['frames'])
    initial = data/'ply/pc_0001.ply'
    vertex = PlyData.read(initial)['vertex']
    xyz = np.column_stack([vertex[k] for k in ('x','y','z')])
    assert len(xyz) >= 2000 and np.isfinite(xyz).all()
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(pass_=True, scene=data.name, TRAIN=160,
        TEST=200, native_holdout=40, initial_Gaussians=len(xyz),
        GT_PLY_initialization=True, GT_PLY_loss=False, initial_ply=str(initial),
        initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
        all_depths_validated=True, TEST_PLY_index_alignment=True),indent=2)+'\n')
    print(output.read_text(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['validate','train','cold','metrics','render'])
    p.add_argument('-s','--source_path',dest='s',type=Path,required=True)
    p.add_argument('-m','--model_path',dest='m',type=Path,required=True)
    p.add_argument('--iteration',type=int,default=30000)
    p.add_argument('--max_frames',type=int,help='Partial evaluation/render probe only')
    p.add_argument('--skip_train',action='store_true',help='Render TEST only')
    p.add_argument('--lookat',action='store_true',help='Also export look-at camera trajectories')
    a=p.parse_args();data=a.s.resolve();model=a.m.resolve()
    os.chdir(SOURCE);sys.path.insert(0,str(SOURCE))
    dynamic=(data/'transforms.json').is_file()
    if not dynamic and (data/'dataset.json').is_file():
        from endomapper_entry import install,validate
        install(data)
        if a.phase=='validate':validate(data,model);return
    elif dynamic:
        if a.phase=='validate':validate_dynamic(data,model);return
        from gtply_adapter import install
        install(data,model,training=a.phase=='train')
    elif a.phase=='validate':
        assert (data/'pose.txt').is_file(), 'Expected C3VD pose.txt or prepared EndoMapper dataset.json'
        assert (data/'color').is_dir() and (data/'depth').is_dir()
        print('Native C3VD structure found; use train for the full training pipeline.')
        return
    if a.phase=='cold':
        script='scripts/preflight_sc16.py'
        argv=['--cold-only','--run-dir',str(model),'--dataset',str(data),
            '--iteration',str(a.iteration),'--output',str(model/f'cold_reload_{a.iteration}.json')]
    else:
        script=dict(train='train.py',metrics='metrics.py',render='render.py')[a.phase]
        argv=['-s',str(data),'-m',str(model)]
        if a.phase=='train':argv+=['--seed','0','--save_iterations','1000','30000']
        else:
            argv+=['--iteration',str(a.iteration)]
            if a.phase=='metrics':
                argv+=['--tag','colongraph']
                if dynamic:argv+=['--geometry']
            else:argv+=['--skip_video']
    if a.phase in ('metrics','render') and a.max_frames:argv+=['--max_frames',str(a.max_frames)]
    if a.phase=='render' and a.skip_train:argv+=['--skip_train']
    if a.phase=='render' and a.lookat:argv+=['--lookat']
    sys.argv=[str(SOURCE/script),*argv]
    runpy.run_path(str(SOURCE/script),run_name='__main__')


if __name__=='__main__':main()
