"""Native boundary selection, gamma-interpolated Micro factors."""
import numpy as np
import torch
from gaussian_renderer import render


def partition_masks(count,xyz):
    n=len(count);quota=int(np.ceil(.15*n));ids=np.arange(n)
    low=np.lexsort((ids,count.cpu().numpy()))[:quota]
    radius=(xyz-xyz.mean(0)).norm(dim=1).cpu().numpy();outer=np.lexsort((ids,-radius))[:quota]
    mask=torch.zeros(n,device=xyz.device,dtype=torch.bool);mask[low]=True;mask[outer]=True
    return mask


@torch.no_grad()
def boundary_mask(m,s,p,b):
    count=torch.zeros(len(m._xyz),device=m._xyz.device,dtype=torch.int32)
    for cam in s.getTrainCameras():count+=(render(cam,m,p,b)['radii']>0).int()
    return partition_masks(count,m._xyz.detach()),count


def boundary_gate(mask,count,gamma_auto):
    if mask.dtype!=torch.bool or mask.shape!=count.shape:raise ValueError('Boundary shape mismatch')
    native=torch.where(mask,torch.where(count>=3,.15,0.),1.)
    return (1-float(gamma_auto))+float(gamma_auto)*native
