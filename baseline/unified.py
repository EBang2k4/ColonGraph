"""SC16_no_gamma: fixed protocol and relative depth for every scene."""
import math,random
import numpy as np
import torch


def ramp(k,start,end):return min(1.,max(0.,(k-start)/(end-start)))


def rgb_weights(k):
    t=ramp(k,10000,30000)
    return 0.,.8-.4*t,.2,2.+3*t


def depth_weights(k):
    return .25,0.,0.


def flatness_weight(k):
    return .0008*ramp(k,2000,5000)


def ema_rate():return .002


def fold_rgb_weight(k):return .03*ramp(k,10000,11000)


def fold_rgb_l1(rgb,gt,mask):
    if not mask.any():return rgb.sum()*0
    return (rgb-gt).abs().reshape(-1,*mask.shape)[:,mask].mean()


def valid_depth(gt,pred=None):
    valid=torch.isfinite(gt)&(gt>0)&(gt<1e9)
    return valid if pred is None else valid&torch.isfinite(pred)


def depth_terms(pred,gt,k,coarse=False):
    """Relative depth only: independently max-normalized L1, weight .25.

    No raw/tail depth, scale fit, global scene confidence or dataset branch.
    Keep the native valid-pixel normalization for a controlled comparison.
    """
    valid=valid_depth(gt,pred);zero=pred[torch.isfinite(pred)].sum()*0
    if not valid.any():return zero,dict(depth_normalized=zero,depth_raw=zero,depth_tail90=zero)
    p,d=pred[valid],gt[valid]
    pmax,dmax=p.max().clamp_min(1e-6),d.max().clamp_min(1e-6)
    norm=.25*((p/pmax).clamp(0,1)-(d/dmax).clamp(0,1)).abs().mean()
    return norm,dict(depth_normalized=norm,depth_raw=zero,depth_tail90=zero)


def disk_flatness(log_scale_dynamic,k,coarse=False):
    weight=0. if coarse else flatness_weight(k)
    return weight*torch.exp(2*log_scale_dynamic.min(dim=-1).values).mean()


@torch.no_grad()
def observation_gate(count):
    count=count.float();q90=torch.quantile(count,.90)
    return (count/q90.clamp_min(1e-8)).clamp(0,1),float(q90)


class FrameLossSampler:
    """Fixed 75% uniform / 25% residual distribution after Fine2000.

    Draws use replacement; no shuffled queue or dataset-specific override.
    """
    def __init__(self,names,decay=.95):
        if not names or len(set(names))!=len(names):raise ValueError('Need unique TRAIN frames')
        self.names=list(names);self.decay=decay
        self.ema=np.zeros(len(names),dtype=np.float64);self.count=np.zeros(len(names),dtype=np.int64)
    def probabilities(self,k):
        n=len(self.names)
        if k<=2000 or not self.count.any():return np.full(n,1/n)
        seen=self.count>0;values=np.where(seen,self.ema,self.ema[seen].mean()).clip(1e-12)
        weights=np.minimum(values,2.5*values.mean())
        return .75/n+.25*weights/weights.sum()
    def choose(self,k,rng=random):return rng.choices(range(len(self.names)),weights=self.probabilities(k),k=1)[0]
    def update(self,index,value):
        if not math.isfinite(value) or value<0:raise ValueError('Invalid RGB MSE')
        self.ema[index]=value if not self.count[index] else self.decay*self.ema[index]+(1-self.decay)*value
        self.count[index]+=1
    def payload(self):return dict(names=self.names,decay=self.decay,ema=self.ema.copy(),count=self.count.copy())
    @classmethod
    def from_payload(cls,state):
        obj=cls(state['names'],state['decay']);obj.ema=np.asarray(state['ema']).copy();obj.count=np.asarray(state['count']).copy();return obj
