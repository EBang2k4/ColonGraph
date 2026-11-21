import importlib.util,random,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from baseline.unified import (depth_weights,depth_terms,flatness_weight,disk_flatness,rgb_weights,continuous_depth_gate,FrameLossSampler,raw_recovery,ema_rate,fold_rgb_l1,fold_rgb_weight)
from baseline.boundary import boundary_gate,partition_masks
from utils.trihead import SC16TriHead
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'tests/fixtures/v5_refine'

def installed(relative):
    spec=importlib.util.spec_from_file_location('installed_'+Path(relative).stem,PARENT/relative);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class CleanTests(unittest.TestCase):
    def test_depth_schedules_reset_order_and_held_geometry(self):
        for k in (1,2000,3000,3001,3200,3400,5000,6000,6001,6400,8000,9000,9001,9400,10000,22000,30000):
            for g in (0.,.3,.99952,1.):
                nw,rw,tw=depth_weights(k,g)
                a=min(1.,max(0.,(k-6000)/4000))
                self.assertAlmostEqual(nw,.25-.245*(1-g)*min(1.,max(0.,(k-8000)/14000)))
                self.assertAlmostEqual(tw,.06*g*a)
                self.assertAlmostEqual(flatness_weight(k,g),(1-g)*.001+g*(.0005+.0003*a))
                self.assertGreaterEqual(rw,0.)
        for reset in (3000,6000,9000):
            self.assertEqual(raw_recovery(reset),1.)
            self.assertEqual(raw_recovery(reset+1),1/400)
            self.assertEqual(raw_recovery(reset+200),.5)
            self.assertEqual(raw_recovery(reset+400),1.)
        self.assertAlmostEqual(depth_weights(1,1.)[1],.15)
        for k in (10000,20000,30000):np.testing.assert_allclose(depth_weights(k,1.),[.25,.35,.06])
        self.assertAlmostEqual(depth_weights(30000,0.)[0],.005)

    def test_raw_tail_formula_and_gradients(self):
        pred=(1+torch.arange(100,dtype=torch.double)/100).requires_grad_();gt=torch.ones(100,dtype=torch.double)
        _,parts=depth_terms(pred,gt,10000,1.)
        expected=.35*torch.sqrt((pred-gt).square()+1e-8).mean()
        torch.testing.assert_close(parts['depth_raw'],expected)
        grad=torch.autograd.grad(parts['depth_tail90'],pred)[0]
        self.assertEqual(grad.nonzero().flatten().tolist(),list(range(90,99)))
        self.assertAlmostEqual(float(parts['depth_tail90']),.0564)

    def test_normalized_depth_gradient_metric_endpoint_50x_late(self):
        p=torch.linspace(.5,3,100,dtype=torch.double,requires_grad=True);d=torch.linspace(1,4,100,dtype=torch.double)
        _,a=depth_terms(p,d,30000,0.);_,b=depth_terms(p,d,30000,1.)
        ga=torch.autograd.grad(a['depth_normalized'],p,retain_graph=True)[0]
        gb=torch.autograd.grad(b['depth_normalized'],p)[0]
        torch.testing.assert_close(gb,50*ga)

    def test_gamma_rational_train_observations(self):
        for r in (0.,.148,1.,764.4):
            self.assertAlmostEqual(continuous_depth_gate([torch.tensor(r,dtype=torch.double)])['gamma_auto'],1/(1+r**4))

    def test_rgb_endpoints_and_linear_interpolation(self):
        old=installed('baseline/unified.py')
        for k in (1,10000,10001,20000,30000):
            torch.testing.assert_close(torch.tensor(rgb_weights(k,0.)[1:]),torch.tensor(old.rgb_weights(k,0.)),rtol=0,atol=0)
            self.assertEqual(rgb_weights(k,1.),(1.,0.,0.,0.) if k<=10000 else (0.,.8-.25*(k-10000)/20000,.18,3.+2.*(k-10000)/20000))
            np.testing.assert_allclose(rgb_weights(k,.3),.7*np.array(rgb_weights(k,0.))+.3*np.array(rgb_weights(k,1.)))

    def test_sampler_interpolates_without_uniform_queue(self):
        old=installed('baseline/unified.py').FrameLossSampler(list('abcd'))
        zero=FrameLossSampler(list('abcd'),gamma_auto=0.);one=FrameLossSampler(list('abcd'),gamma_auto=1.);mid=FrameLossSampler(list('abcd'),gamma_auto=.3)
        for i,value in enumerate([1.,2.,20.,.1]):
            for s in (old,zero,one,mid):s.update(i,value)
        for k in (1,2000,2001,10000,30000):
            np.testing.assert_array_equal(zero.probabilities(k),old.probabilities(k))
            np.testing.assert_allclose(one.probabilities(k),.25)
            np.testing.assert_allclose(mid.probabilities(k),.7*zero.probabilities(k)+.3*one.probabilities(k))
        self.assertFalse(hasattr(one,'uniform_queue'))
        cold=FrameLossSampler.from_payload(mid.payload());state=random.getstate();a=[mid.choose(30000) for _ in range(50)];random.setstate(state);self.assertEqual(a,[cold.choose(30000) for _ in range(50)])

    def test_boundary_native_and_interpolated_factors(self):
        mask=torch.tensor([True,True,True,False]);count=torch.tensor([0,2,3,0])
        for g in (0.,.3,.99952,1.):
            torch.testing.assert_close(boundary_gate(mask,count,g),(1-g)+g*torch.tensor([0.,0.,.15,1.]))
        self.assertTrue((boundary_gate(mask,count,0.)==1).all())
        self.assertGreater(float(boundary_gate(mask,count,.99952)[0]),0.)

    def test_trunk_initialization_and_gamma_zero_exact_v5(self):
        cfg=SimpleNamespace(appearance_seed=7)
        old=installed('utils/trihead.py').SC16TriHead(cfg,2000,12);new=SC16TriHead(cfg,2000,12)
        for k,v in old.state_dict().items():torch.testing.assert_close(new.state_dict()[k],v,atol=0,rtol=0)
        with torch.no_grad():
            for name in ('gain_head','additive_head','micro_head'):
                getattr(old,name).bias.fill_(.2);getattr(new,name).bias.fill_(.2)
        for app in (old,new):app.micro_iteration.fill_(15000)
        inputs=(.3,torch.rand(12,3),torch.rand(12,16),torch.zeros(12,4,dtype=torch.long),torch.full((12,4),.25),torch.ones(3))
        reference=old.forward_micro(*inputs)
        for g in (0.,2.93e-12):
            new.set_gamma(g);actual=new.forward_micro(*inputs)
            for a,b in [(reference[0][0],actual[0][0]),(reference[1],actual[1]),(reference[2],actual[2])]:torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_channel_gate_and_micro_native_endpoints(self):
        app=SC16TriHead(SimpleNamespace(),2000,6);x=torch.randn(6,37)
        app.set_gamma(1.);h=app.hidden_features(x);self.assertFalse(h[:,64:].any())
        v=torch.linspace(0,1,6);app.v_norm.copy_(v)
        with torch.no_grad():app.micro_head.bias.fill_(.5)
        inputs=(.3,torch.rand(6,3),torch.rand(6,16),torch.zeros(6,4,dtype=torch.long),torch.full((6,4),.25),torch.ones(3))
        for k in (6000,8000,10000,11000,12000,30000):
            app.micro_iteration.fill_(k)
            for g in (0.,1.):
                app.set_gamma(g);_,offset,raw=app.forward_micro(*inputs)
                alpha=min(1.,max(0.,(k-(6000+4000*g))/(4000-2000*g)))
                bound=alpha*(.004-.0015*g)*((1-g)*(.25+.75*v)+g*(.15+.85*v.square()))
                torch.testing.assert_close(offset,bound[:,None]*raw)

    def test_native_graph_builders_and_macro_forward_unchanged(self):
        # topology.py now accepts disconnected patches; its connected path is
        # checked bitwise against this same fixture in test_sc16_graphs.py.
        for name in ['baseline/graphs.py','baseline/selector.py','utils/graph_forward.py','utils/stage12.py']:
            self.assertEqual((ROOT/name).read_bytes(),(PARENT/name).read_bytes(),name)
        from scene.gaussian_model import GaussianModel
        for name in ('_query_node_motion','deform_geometry_from_nodes'):
            import inspect
            old=Path(PARENT/'scene/gaussian_model.py').read_text();source=inspect.getsource(getattr(GaussianModel,name));self.assertIn(source,old)

    def test_ema_once_after_optimizer_and_native_moments(self):
        from baseline.training import gradients_step
        x=torch.nn.Parameter(torch.ones(12,3));ema=torch.zeros_like(x)
        m=SimpleNamespace(_xyz=x,sc16_state=dict(x_ema=ema,ema_updates=0),fine_optimizer_steps=0,gamma_auto=.7,optimizer=torch.optim.Adam([dict(params=[x],name='xyz')],lr=.01))
        before=ema.clone();xyz_before=x.detach().clone()
        def opacity():
            self.assertTrue(torch.equal(ema,before));self.assertFalse(torch.equal(x,xyz_before))
        gradients_step(m,x.square().sum(),fine_iteration=1,opacity_policy=opacity)
        torch.testing.assert_close(ema,torch.lerp(before,x.detach(),ema_rate(.7)),atol=0,rtol=0)
        self.assertEqual(m.fine_optimizer_steps,1)

    def test_boundary_j8_prior_gradient_and_cold_reload(self):
        from utils.ggas import AdaptiveSkinning
        p=torch.tensor([[.1,.2,.3,.4]]).expand(4,-1).clone()
        skin=AdaptiveSkinning(torch.arange(4).expand(4,-1),p,p,True)
        with torch.no_grad():skin.delta.copy_(torch.tensor([[.2,-.4,.6,-.1]]).expand_as(p))
        # Unscaled endpoint retains parent's learned weights.
        torch.testing.assert_close(skin.weights(),torch.softmax(p.log()+skin.delta,dim=-1))
        scale=torch.tensor([0.,.15,1.,.5]);skin.residual_scale.copy_(scale[:,None])
        torch.testing.assert_close(skin.weights(),torch.softmax(p.log()+scale[:,None]*skin.delta,dim=-1))
        torch.testing.assert_close(skin.weights()[0],p[0])
        loss=(skin.weights()*torch.arange(4)).sum()+skin.kl();loss.backward()
        self.assertEqual(float(skin.delta.grad[0].abs().sum()),0.)
        self.assertGreater(float(skin.delta.grad[1:].abs().sum()),0.)
        cold=AdaptiveSkinning.from_payload(skin.payload(),'cpu')
        torch.testing.assert_close(cold.weights(),skin.weights(),atol=0,rtol=0)

    def test_u8_boundary_scales_forward_and_m2_field_only(self):
        from scene.gaussian_model import GaussianModel
        n=4;xyz=torch.zeros(n,3);macro=torch.full_like(xyz,.3);micro=torch.full_like(xyz,.1)
        harm=torch.arange(1,13,dtype=torch.float).reshape(n,3).requires_grad_()
        gate=torch.tensor([0.,.15,1.,.5])
        app=SimpleNamespace(micro_gate=gate,forward_micro=lambda *a:(torch.zeros(n,3),micro,micro))
        graph=SimpleNamespace(gaussian_node_indices=torch.zeros(n,4,dtype=torch.long),gaussian_node_weights=torch.full((n,4),.25))
        m=SimpleNamespace(profile_deformation=False,deformation_mode='node',deform_geometry_from_nodes=lambda t:(xyz+macro,xyz,torch.ones(n,4)),sc16_state={},color_model='node_residual_mlp',appearance_model=app,appearance_graph=graph,node_mlp=SimpleNamespace(position_scale=torch.ones(3)),args=SimpleNamespace(appearance_mode='sc16_trihead'),harmonic_nodes=SimpleNamespace(micro_factor=lambda:torch.ones(n,1),correction=lambda t:harm))
        out=GaussianModel.deform(m,xyz,xyz,torch.ones(n,4),torch.ones(n,1),xyz,.2,torch.zeros(n,16))
        torch.testing.assert_close(out[0],macro+micro+gate[:,None]*harm)
        torch.testing.assert_close(m._sc16_node,macro+gate[:,None]*harm)
        out[0].sum().backward();torch.testing.assert_close(harm.grad,gate[:,None].expand_as(harm))

    def test_coherence_weights_only_node_canon_gradients(self):
        from utils.sc16 import compute_sc16_m2_loss
        torch.manual_seed(3);n=20
        x=torch.randn(n,3,requires_grad=True);node=torch.randn(n,3,requires_grad=True);micro=torch.randn(n,3,requires_grad=True)
        state=dict(sc16_idx=torch.arange(n)[:,None].add(torch.arange(1,17)).remainder(n),w_surf=torch.full((n,16),1/16),x_ema=torch.randn(n,3))
        base,_=compute_sc16_m2_loss(x,node,micro,state)
        stiff,_=compute_sc16_m2_loss(x,node,micro,state,coherence=1.6)
        a=torch.autograd.grad(base,(x,node,micro),retain_graph=True);b=torch.autograd.grad(stiff,(x,node,micro))
        for old,new,scale in zip(a,b,(1.6,1.6,1.)):torch.testing.assert_close(new,scale*old)

    def test_fold_loss_uses_input_depth_and_only_selected_pixels(self):
        from utils.fold_diagnostics import fold_mask
        d=torch.ones(10,10);d[:,5:]=2;valid=torch.ones_like(d,dtype=torch.bool);valid[0]=False
        mask=fold_mask(d,valid);self.assertEqual(int(mask.sum()),9);self.assertFalse(mask[0].any())
        self.assertTrue(((mask.nonzero()[:,1]==4)|(mask.nonzero()[:,1]==5)).all())
        rgb=torch.ones(1,3,10,10,requires_grad=True);loss=fold_rgb_l1(rgb,torch.zeros_like(rgb),mask)
        loss.backward();self.assertEqual(int(rgb.grad[0,0].count_nonzero()),9)
        self.assertEqual(fold_rgb_weight(10000,1),0.)
        self.assertAlmostEqual(fold_rgb_weight(10500,1),.015)
        self.assertAlmostEqual(fold_rgb_weight(30000,1),.03)
        self.assertEqual(fold_rgb_weight(30000,0),0.)

if __name__=='__main__':unittest.main()
