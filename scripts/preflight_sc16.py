"""Read-only cold reload for the no_gamma checkpoint at Fine1000 or Fine30000."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from baseline.checkpoint import load
from baseline.common import write
from utils.exact_split_branchpoint import model_digest,digest
from gaussian_renderer import render
p=argparse.ArgumentParser()
p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
p.add_argument('--iteration',type=int,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--cold-only',action='store_true');a=p.parse_args()
report=dict(pass_=False,iteration=a.iteration,protocol='SC16_no_gamma_relative_v1')
try:
 m,s,pipe,b,c,state=load(a.run_dir,a.dataset,a.iteration)
 assert not hasattr(m,'gamma_auto') and not hasattr(m.appearance_model,'gamma_auto')
 assert len(m.deformation_graph.node_xyz)==len(m.appearance_graph.node_xyz)==2000
 assert m.sc16_state['ema_updates']==m.fine_optimizer_steps==a.iteration
 assert torch.all(m.appearance_model.micro_gate==1)
 assert sum(p.numel() for p in m.appearance_model.parameters())==29833
 assert not hasattr(m,'stage11_boundary')
 if a.iteration==1000:
  assert m.skinning is None and m.graph_motion_residual is None and not hasattr(m,'harmonic_nodes')
 else:
  assert m.skinning.indices.shape==(len(m._xyz),8)
  assert torch.all(m.skinning.residual_scale==1)
  assert 1<=len(m.harmonic_nodes.parents)<=150
  assert float(m.skinning.phase)==1
 setup=a.run_dir/'setup';coarse=json.loads((setup/'coarse_audit.json').read_text());sc=json.loads((setup/'sc16.json').read_text())
 assert coarse['adam_steps']==100 and all(v==100 for v in coarse['canonical_Adam']['steps'].values())
 assert sc['EMA_rate']==.002 and sc['build_count']==1
 assert digest({k:m.sc16_state[k] for k in ('sc16_idx','w_surf','sigma8_squared')})==sc['graph_sha256']
 before=(model_digest(m),digest(m.optimizer.state_dict()))
 with torch.no_grad():
  for cam in (s.getTrainCameras()[0],s.getTestCameras()[0]):
   q=render(cam,m,pipe,b)
   assert all(torch.isfinite(q[k]).all() for k in ('render','depth','alpha','transformed_points'))
   tol=4*torch.finfo(m._xyz.dtype).eps*max(1.,float(m._xyz.abs().max()))
   torch.testing.assert_close(q['transformed_points'],m._xyz+q['g2g_node']+q['micro_offset'],rtol=0,atol=tol)
 assert before==(model_digest(m),digest(m.optimizer.state_dict()))
 report.update(pass_=True,exact_model_Adam_reload=True,TRAIN_TEST_render_finite=True,
  no_gamma=True,no_boundary_damping=True,full96=True,coarse_Adam_steps=100,fine_Adam_steps=a.iteration)
finally:write(a.output,report)
print(json.dumps(report,indent=2))
