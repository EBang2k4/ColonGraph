"""Opt-in metadata adapter; original C3VD behavior is preserved for other datasets."""
import json
from pathlib import Path
import numpy as np


def install():
    import scene.endo_loader as endo
    native = endo.C3VD_Dataset
    if getattr(native, '_endomapper_metadata_adapter', False):
        return

    class MetadataC3VD(native):
        _endomapper_metadata_adapter = True

        def __init__(self, datadir, downsample=1., test_every=8, mode='monocular'):
            path = Path(datadir)/'dataset.json'
            if not path.exists():
                super().__init__(datadir,downsample=downsample,test_every=test_every,mode=mode)
                return
            meta = json.loads(path.read_text())
            assert meta['schema']=='endomapper_c3vd_v1', 'Unknown dataset metadata schema'
            assert meta['status']=='ready', 'Generate and validate depth first'
            assert downsample==1., 'Prepared EndoMapper is already rectified at its output resolution'
            assert meta['cx']==meta['width']/2 and meta['cy']==meta['height']/2, 'Renderer needs centered intrinsics'
            self._endomapper_meta=meta
            self.image_width,self.image_height=meta['width'],meta['height']
            self.img_wh=(self.image_width,self.image_height)
            self.fx,self.fy,self.cx,self.cy=[meta[key] for key in ['fx','fy','cx','cy']]
            self.png_depth_scale=1.
            self.root_dir=str(datadir);self.downsample=downsample;self.mode=mode
            self.blender2opencv=np.eye(4);self.white_bg=False
            self.transform=endo.T.ToTensor()
            self.load_meta()
            self.image_times=[r['time_normalized'] for r in meta['frames']]
            self.train_idxs=[r['index'] for r in meta['frames'] if r['split']=='train']
            self.test_idxs=[r['index'] for r in meta['frames'] if r['split']=='test']
            self.video_idxs=list(range(len(meta['frames'])))
            self.maxtime=1.
            for i,r in enumerate(meta['frames']):
                assert Path(self.image_paths[i]).name==r['file_name']
                assert Path(self.depth_paths[i]).stem==Path(r['file_name']).stem

        def format_infos(self, split):
            cameras=super().format_infos(split)
            if hasattr(self,'_endomapper_meta'):
                for camera in cameras:
                    r=self._endomapper_meta['frames'][camera.uid]
                    camera.source_split=r['split'].upper()
                    camera.source_dataset=self.root_dir
                    camera.original_image_name=r['original_file_name']
            return cameras

    endo.C3VD_Dataset=MetadataC3VD
