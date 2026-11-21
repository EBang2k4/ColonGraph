"""Create G3 and J8 from the current run while preserving frozen SC16."""
import torch,numpy as np
from baseline.common import write
from utils.exact_split_branchpoint import digest

@torch.no_grad()
def build_g3(m,cameras,out):
    from baseline.topology import build_e4
    from utils.graph_forward import repair_gaussian_k4_minimal
    g=m.deformation_graph;x=m._xyz.detach();z=g.node_xyz
    if not hasattr(m,'sc16_state'):
        raise RuntimeError('G3 requires the postcoarse frozen SC16 state')
    sc16=m.sc16_state['sc16_idx']
    frozen_before=digest({key:m.sc16_state[key] for key in ('sc16_idx','w_surf','sigma8_squared')})
    graph=build_e4(x.cpu(),z.cpu(),g.gaussian_node_indices.cpu(),g.gaussian_node_weights.cpu(),sc16.cpu())
    edges=graph.edge_indices.to(x.device);weights=graph.edge_weights.to(x.device)
    ids,w,changed,fallback,audit=repair_gaussian_k4_minimal(x,z,g.gaussian_node_indices,g.gaussian_node_weights,edges)
    if fallback.any():
        raise RuntimeError('G3 K4 repair left disconnected Gaussian supports')
    if not cameras:
        raise ValueError('G3 trajectory gating requires TRAIN cameras')
    cameras=sorted(cameras,key=lambda cam:float(cam.time));selected=np.rint(np.linspace(0,len(cameras)-1,16)).astype(int)
    times=x.new_tensor([float(cameras[j].time) for j in selected]);motion=torch.stack([m.node_positions_at_time(t)-z for t in times])
    delta=motion[:,edges[0]]-motion[:,edges[1]];distance=delta.square().sum(-1).mean(0).sqrt();sigma=distance.median().clamp_min(1e-8)
    gated=(weights*torch.exp(-distance.square()/(2*sigma.square()))).clamp_min(1e-12)
    if not torch.isfinite(gated).all():
        raise FloatingPointError('G3 motion gate contains nonfinite weights')
    audit.update(topology=graph.metadata,sc16_sha256=frozen_before,trajectory_view_count=16,
        trajectory_camera_names=[str(cameras[j].image_name) for j in selected],
        trajectory_gate_sigma=float(sigma),SC16_unchanged=True)
    payload=dict(format_version=1,canonical_node_xyz=z,original_k4_indices=g.gaussian_node_indices,original_k4_weights=g.gaussian_node_weights,
        graph_k4_indices=ids,graph_k4_weights=w,changed_mask=changed,fallback_mask=fallback,surface_edge_indices=edges,
        surface_edge_weights=weights,trajectory_gated_edge_weights=gated,trajectory_times=times,motion_reference_p95={},audit=audit)
    path=out/'setup/g3.pth';path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({k:v.cpu() if torch.is_tensor(v) else v for k,v in payload.items()},path)
    m.args.graph_forward_mode='g3';m.args.graph_forward_reference=str(path);m.initialize_graph_forward(str(path));m.add_graph_residual_optimizer_group()
    if frozen_before != digest({key:m.sc16_state[key] for key in ('sc16_idx','w_surf','sigma8_squared')}):
        raise RuntimeError('G3 construction or K4 repair modified frozen SC16')
    write(out/'setup/g3_audit.json',dict(TRAIN_only=True,source='current2k state',nodes=len(z),edges=edges.shape[1],**audit))

@torch.no_grad()
def build_j8(m,out,seed):
    from utils.graph_forward import _dense_adjacency
    from utils.geometry_blending import graph_spacing
    from utils.ggas_v2 import connected_growth,warm_start_prior
    from utils.ggas import initialize
    g=m.deformation_graph;x=m._xyz.detach();nodes=g.node_xyz;e=m.graph_motion_residual.edge_indices
    adj=_dense_adjacency(e,len(nodes));two=adj|(adj.float()@adj.float()>0);two.fill_diagonal_(True)
    h,_=graph_spacing(nodes,e);ids=g.gaussian_node_indices;w=g.gaussian_node_weights;anchor=ids.gather(1,w.argmax(1)[:,None])[:,0]
    indices=[];prior=[]
    for start in range(0,len(x),512):
        dist=torch.cdist(x[start:start+512],nodes,compute_mode='donot_use_mm_for_euclid_dist');score=dist.square()/(2*h[anchor[start:start+512],None].square())
        selected=connected_growth(ids[start:start+512],adj,two,score);indices.append(selected.cpu());prior.append(warm_start_prior(score,selected,w[start:start+512]).cpu())
    q=dict(format_version=1,spatial_graph_indices=torch.cat(indices),spatial_graph_prior=torch.cat(prior),source_xyz_sha256=digest(x),
        original_indices_sha256=digest(ids),original_weights_sha256=digest(w))
    path=out/'setup/j8.pth';path.parent.mkdir(parents=True,exist_ok=True);torch.save(q,path)
    m.args.ggas_candidates=str(path);m.args.ggas_variant='J_NO_MOTION_SELECTION';m.args.ggas_study_version=2
    initialize(m,out)
    write(out/'setup/j8_audit.json',dict(TRAIN_only=True,source='current5k state',K=8,spatial_only=True,nodes=len(nodes),
        prior_new_mass_max=float(q['spatial_graph_prior'][:,4:].sum(1).max()),
        ramp_start=5000,ramp_end=m.args.ggas_ramp_end,lambda_KL=m.args.ggas_lambda))

@torch.no_grad()
def build_m2(m,boundary,out):
    raise RuntimeError('Legacy static-reference M2 is disabled; initialize EMA SC16 once after coarse')
