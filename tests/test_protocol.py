import unittest
from types import SimpleNamespace
import numpy as np
import torch
from baseline.unified import depth_terms,rgb_weights,FrameLossSampler,flatness_weight,ema_rate
from utils.trihead import SC16TriHead
from utils.sc16 import compute_sc16_m2_loss,update_sc16_ema

class ProtocolTests(unittest.TestCase):
 def test_relative_depth_scale_invariance_and_gradients(self):
  p=torch.tensor([[[1.,3.,4.,2.]]],requires_grad=True);d=torch.tensor([[[2.,4.,8.,0.]]])
  a,parts=depth_terms(p,d,30000)
  b,_=depth_terms(p*7,d*19,30000)
  torch.testing.assert_close(a,b)
  self.assertEqual(float(parts['depth_raw']),0);self.assertEqual(float(parts['depth_tail90']),0)
  a.backward();self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0)
  self.assertEqual(float(p.grad[...,3]),0)
 def test_no_valid_depth(self):
  p=torch.ones(4,requires_grad=True);d=torch.tensor([0.,-1.,float('nan'),float('inf')])
  loss,_=depth_terms(p,d,10000);loss.backward()
  self.assertEqual(float(loss),0);self.assertTrue(torch.equal(p.grad,torch.zeros_like(p)))
 def test_rgb_continuity_and_endpoint(self):
  np.testing.assert_allclose(rgb_weights(1),(0,.8,.2,2))
  np.testing.assert_allclose(rgb_weights(30000),(0,.4,.2,5))
  self.assertLess(max(abs(a-b) for a,b in zip(rgb_weights(10000),rgb_weights(10001))),.001)
  self.assertEqual(flatness_weight(2000),0);self.assertEqual(flatness_weight(30000),.0008)
  self.assertEqual(ema_rate(),.002)
 def test_sampler_serialization_and_mixture(self):
  s=FrameLossSampler(['a','b','c']);s.update(0,1);s.update(1,2);s.update(2,100)
  p=s.probabilities(3000);self.assertAlmostEqual(float(p.sum()),1)
  self.assertTrue((p>=.75/3).all())
  np.testing.assert_array_equal(p,FrameLossSampler.from_payload(s.payload()).probabilities(3000))
  np.testing.assert_allclose(s.probabilities(2000),[1/3]*3)
 def test_trihead_full_width_micro_bound_and_reload(self):
  m=SC16TriHead(SimpleNamespace(appearance_seed=0),num_gaussians=2)
  self.assertFalse(hasattr(m,'gamma_auto'))
  # Exercise the upper32 channels explicitly: no hidden channel gate remains.
  with torch.no_grad():
   for layer in (m.trunk[0],m.trunk[2]):layer.weight.zero_();layer.bias.fill_(1)
  self.assertTrue(torch.equal(m.hidden_features(torch.zeros(2,37)),torch.ones(2,96)))
  ids=torch.tensor([[0,1,2,3],[4,5,6,7]]);w=torch.full((2,4),.25)
  emb=torch.zeros(2,16);colors=torch.ones(2,3)*.4
  c,dx,raw=m.forward_micro(0.,colors,emb,ids,w,torch.tensor(2.))
  torch.testing.assert_close(c[0],colors);self.assertEqual(float(dx.abs().max()),0)
  with torch.no_grad():m.micro_head.bias.fill_(20);m.v_norm.copy_(torch.tensor([0.,1.]))
  m.micro_iteration.fill_(6000)
  self.assertEqual(float(m.forward_micro(0.,colors,emb,ids,w,torch.tensor(2.))[1].abs().max()),0)
  m.micro_iteration.fill_(10000)
  dx=m.forward_micro(0.,colors,emb,ids,w,torch.tensor(2.))[1]
  torch.testing.assert_close(dx,torch.tensor([[.0015]*3,[.006]*3]))
  other=SC16TriHead(SimpleNamespace(appearance_seed=0),num_gaussians=2);other.load_state_dict(m.state_dict())
  torch.testing.assert_close(dx,other.forward_micro(0.,colors,emb,ids,w,torch.tensor(2.))[1],rtol=0,atol=0)
 def test_ema_and_m2(self):
  x=torch.randn(20,3,requires_grad=True);idx=torch.stack([(torch.arange(16)+i+1)%20 for i in range(20)])
  state=dict(sc16_idx=idx,w_surf=torch.ones(20,16)/16,x_ema=x.detach().clone(),ema_updates=0)
  node=torch.ones_like(x)*3;micro=torch.zeros_like(x)
  loss,_=compute_sc16_m2_loss(x,node,micro,state,coherence=1)
  self.assertLess(float(loss),1e-10)
  old=state['x_ema'].clone()
  with torch.no_grad():x.add_(.1)
  update_sc16_ema(x,state,eta=.002,fine_iteration=1)
  torch.testing.assert_close(state['x_ema'],old+.0002)
  self.assertEqual(state['ema_updates'],1)

if __name__=='__main__':unittest.main()
