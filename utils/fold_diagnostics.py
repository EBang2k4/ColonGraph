import torch

def fold_mask(gtdepth,valid):
    """Fixed input-depth mask (TRAIN loss / TEST diagnostic). Top10% fixed GT/prior depth-gradient pixels, stable ID ties."""
    d=gtdepth.squeeze();v=valid.bool().squeeze();g=torch.zeros_like(d)
    dx=torch.where(v[:,1:]&v[:,:-1],(d[:,1:]-d[:,:-1]).abs(),0.)
    dy=torch.where(v[1:]&v[:-1],(d[1:]-d[:-1]).abs(),0.)
    g[:,:-1]+=dx;g[:,1:]+=dx;g[:-1]+=dy;g[1:]+=dy
    ids=v.flatten().nonzero().flatten();k=max(1,int(len(ids)*.1))
    order=torch.argsort(g.flatten()[ids],descending=True,stable=True)
    mask=torch.zeros_like(v).flatten();mask[ids[order[:k]]]=True
    return mask.reshape_as(v)
