"""Read-only TRAIN/TEST evaluation and whole-TEST rendering throughput."""
import json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from gaussian_renderer import render
from baseline.checkpoint import load
from baseline.common import write
from utils.exact_split_branchpoint import model_digest,digest


def latest(path,iteration):
    return iteration if iteration>=0 else max(int(p.stem.split('_')[-1]) for p in path.glob('fine_state_*.pth'))


def cloud_metric(pred,gt):
    from scipy.spatial import cKDTree
    a=cKDTree(gt).query(pred,workers=2)[0];b=cKDTree(pred).query(gt,workers=2)[0]
    return dict(CH=float(np.mean(a*a)+np.mean(b*b)),HD95=float(max(np.quantile(a,.95),np.quantile(b,.95))),
        CH_pred_to_GT=float(np.mean(a*a)),CH_GT_to_pred=float(np.mean(b*b)),
        HD95_pred_to_GT=float(np.quantile(a,.95)),HD95_GT_to_pred=float(np.quantile(b,.95)))


@torch.no_grad()
def benchmark(m,cams,p,b):
    for i in range(10):render(cams[i%len(cams)],m,p,b)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    wall=[];cuda=[]
    for cam in tqdm(cams,desc='All TEST render timing'):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize();t=time.perf_counter();start.record()
        q=render(cam,m,p,b);end.record();end.synchronize()
        wall.append(time.perf_counter()-t);cuda.append(start.elapsed_time(end)/1000.)
        del q
    return dict(FPS=len(cams)/sum(wall),CUDA_FPS=len(cams)/sum(cuda),frames=len(cams),
        wall_seconds=sum(wall),cuda_seconds=sum(cuda),per_view_wall_seconds=wall,per_view_cuda_seconds=cuda,
        peak_VRAM_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
        protocol='10 warmups; each TEST camera once; synchronized wall and CUDA events; render only, no IO/metrics')


@torch.no_grad()
def evaluate(args):
    from utils.image_utils import psnr,ssim,lpips_score
    from utils.fold_diagnostics import fold_mask
    from utils.general_utils import build_rotation
    path=args.model_path.resolve();iteration=latest(path,args.iteration);data=args.source_path.resolve()
    tag=getattr(args,'tag',None) or 'colongraph'
    dest=path/'evaluation'/('iteration_'+str(iteration)+'_'+tag+('_probe' if args.max_frames else ''))
    dest.mkdir(parents=True,exist_ok=False)
    m,s,p,b,c,state=load(path,data,iteration)
    before=(model_digest(m),digest(m.optimizer.state_dict()),digest(m.harmonic_nodes.payload() if hasattr(m,'harmonic_nodes') else None))
    cams=s.getTestCameras();timing=benchmark(m,cams,p,b)
    write(dest/'timing.json',timing)
    train_rows=[]
    train_cams=s.getTrainCameras()[:args.max_frames] if args.max_frames else s.getTrainCameras()
    for cam in tqdm(train_cams,desc='TRAIN PSNR read-only'):
        rgb=render(cam,m,p,b)['render'].clamp(0,1);gt=cam.original_image[:3].cuda().float()
        a=(rgb*255+.5).to(torch.uint8).float()/255;g=(gt*255+.5).to(torch.uint8).float()/255
        train_rows.append(dict(frame=cam.image_name,PSNR=float(psnr(a[None],g[None]).mean())))
    with (dest/'train_per_view.jsonl').open('w') as f:
        for row in train_rows:f.write(json.dumps(row)+'\n')
    selected=cams[:args.max_frames] if args.max_frames else cams;rows=[];fold_hashes=[]
    for idx,cam in enumerate(tqdm(selected,desc='TEST metrics')):
        q=render(cam,m,p,b);rgb=q['render'].clamp(0,1);gt=cam.original_image[:3].cuda().float()
        a=(rgb*255+.5).to(torch.uint8).float()/255;g=(gt*255+.5).to(torch.uint8).float()/255
        row=dict(frame=cam.image_name,PSNR=float(psnr(a[None],g[None]).mean()),SSIM=float(ssim(a[None],g[None])),
            LPIPS_A=float(lpips_score(a[None],g[None],'alex').mean()),LPIPS_V=float(lpips_score(a[None],g[None],'vgg').mean()),
            RGB_L1=float((rgb-gt).abs().mean()),RGB_MSE=float((rgb-gt).square().mean()))
        dep=cam.original_depth.cuda().float().squeeze();pred=q['depth'].squeeze()
        if not torch.isfinite(pred).all():raise FloatingPointError('Nonfinite rendered TEST depth')
        valid=torch.isfinite(dep)&(dep>0)&(dep<1e9)
        if not state['is_c3vd']:
            name=getattr(cam,'original_image_name',cam.image_name.removeprefix('test__'))
            alpha=torch.tensor(np.array(Image.open(data/'test/img'/(name+'.png')).convert('RGBA'))[...,3],device='cuda')
            valid &= alpha>0
        if not valid.any():raise ValueError('No valid depth pixels: '+cam.image_name)
        pn=(pred/pred[valid].max().clamp_min(1e-6)).clamp(0,1);gn=(dep/dep[valid].max().clamp_min(1e-6)).clamp(0,1)
        row['Depth_MSE_normalized']=float((pn-gn).square()[valid].mean())
        raw_mse=float((pred-dep).square()[valid].mean())
        row['Prior_Depth_MSE_raw' if state['is_c3vd'] else 'Depth_MSE_raw']=raw_mse
        fold=fold_mask(dep,valid);fold_hashes.append(dict(frame=cam.image_name,sha256=hashlib.sha256(fold.cpu().numpy().tobytes()).hexdigest(),pixels=int(fold.sum())))
        fold_mse=(a-g).square()[:,fold].mean()
        row['Fold_RGB_PSNR']=float(-10*torch.log10(fold_mse.clamp_min(1e-15)))
        row['Fold_Depth_RMSE_normalized']=float((pn-gn).square()[fold].mean().sqrt())
        fold_raw=float((pred-dep).square()[fold].mean().sqrt())
        row['Prior_Fold_Depth_RMSE' if state['is_c3vd'] else 'Fold_Depth_RMSE']=fold_raw
        row['fold_pixels']=int(fold.sum())
        if args.geometry and not state['is_c3vd']:
            from plyfile import PlyData
            source=data/'ply'/f'pc_{idx+1:04d}.ply';vertex=PlyData.read(source)['vertex'];gtcloud=np.column_stack([vertex[n] for n in ['x','y','z']])
            xyz=q['transformed_points'];_,logscale,rotation=m.deform_geometry_from_nodes(cam.time)
            scale=m.scaling_activation(logscale).clamp_max(.05*m.spatial_lr_scale)
            opacity=m.get_opacity.squeeze();keep=opacity>0;op=opacity[keep]
            count=(((op-op.min())/(op.max()-op.min()+1e-8))*10).long().clamp_min(1)
            noise=torch.randn((len(xyz),10,3),device='cuda',generator=torch.Generator(device='cuda').manual_seed(1729+idx))[keep]
            chosen=torch.arange(10,device='cuda')[None]<count[:,None]
            points=(torch.bmm(noise*scale[keep,None],build_rotation(rotation[keep]).transpose(1,2))+xyz[keep,None])[chosen].cpu().numpy()
            row.update(cloud_metric(points,gtcloud))
            del noise,points,gtcloud
        dx=(rgb[:,:,1:]-rgb[:,:,:-1])-(gt[:,:,1:]-gt[:,:,:-1]);dy=(rgb[:,1:,:]-rgb[:,:-1,:])-(gt[:,1:,:]-gt[:,:-1,:])
        row['image_gradient_L1']=.5*float(dx.abs().mean()+dy.abs().mean());rows.append(row)
        with (dest/'per_view.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        del q
    assert before==(model_digest(m),digest(m.optimizer.state_dict()),digest(m.harmonic_nodes.payload() if hasattr(m,'harmonic_nodes') else None))
    mean={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='frame'}
    mean['TRAIN_PSNR']=float(np.mean([r['PSNR'] for r in train_rows]));mean['TEST_PSNR']=mean['PSNR']
    runtime=json.loads((path/'runtime.json').read_text())
    write(dest/'fold_masks.json',dict(definition='Top10% valid GT/prior adjacent absolute depth-gradient; stable pixel-ID ties',frames=fold_hashes))
    write(dest/'summary.json',dict(metrics=mean,FPS=timing['FPS'],CUDA_FPS=timing['CUDA_FPS'],
        peak_VRAM_MiB=runtime['peak_VRAM_MiB'],inference_peak_VRAM_MiB=timing['peak_VRAM_MiB'],
        training_wall_seconds=runtime['training_wall_seconds'],training_protocol=state['format'],VRAM_definition='training PyTorch max_memory_allocated; inference reported separately',
        frames=len(rows),total_TEST=len(cams),TRAIN_frames=len(train_rows),checkpoint=iteration,
        checkpoint_model_sha256=state['model_sha256'],checkpoint_format=state['format'],
        depth_modality='estimated prior; raw prior error is not metric GT' if state['is_c3vd'] else 'metric GT in native dataset coordinates',
        physical_mm_conversion_verified=False,partial=bool(args.max_frames),read_only=True))
    print(json.dumps(mean,indent=2));print('Results:',dest)
