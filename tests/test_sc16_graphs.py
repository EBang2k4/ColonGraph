"""CPU checks for SC16 -> G3, connected J8 and TRAIN-only U8 mechanics."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from baseline.graphs import build_g3, build_m2
from baseline.selector import intrinsic_strain
from baseline.topology import build_e4, build_gaussian_surface
from utils.ggas import AdaptiveSkinning
from utils.ggas_v2 import connected_growth, warm_start_prior
from utils.graph_forward import (
    GraphMotionResidual, _dense_adjacency, k4_topology_tensors,
    repair_gaussian_k4_minimal,
)
from utils.stage12 import HarmonicNodes


def fixture():
    generator = torch.Generator().manual_seed(731)
    xyz = torch.rand(80, 3, generator=generator)
    nodes = xyz[::5].clone()
    distances, k4 = torch.cdist(xyz, nodes).topk(4, largest=False)
    weights = (distances + 1e-8).reciprocal()
    weights /= weights.sum(1, keepdim=True)
    pairwise = torch.cdist(xyz, xyz)
    pairwise.fill_diagonal_(float('inf'))
    sc16 = pairwise.topk(16, largest=False).indices
    return xyz, nodes, k4, weights, sc16


class SC16GraphTests(unittest.TestCase):
    def test_connected_graph_is_bitwise_identical_to_release(self):
        import importlib.util
        path = Path(__file__).parent / 'fixtures/v5_refine/baseline/topology.py'
        spec = importlib.util.spec_from_file_location('original_topology', path)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        args = fixture()
        old, old_d = original.build_e4(*args, return_geodesic=True)
        new, new_d = build_e4(*args, return_geodesic=True)
        for a, b in ((old_d, new_d), (old.edge_indices, new.edge_indices),
                     (old.edge_weights, new.edge_weights)):
            self.assertTrue(torch.equal(a, b))

    def test_disconnected_surface_preserves_components_through_j8(self):
        x, z, ids, w, sc = fixture()
        n, m = len(x), len(z)
        args = (torch.cat((x, x+100)), torch.cat((z, z+100)),
                torch.cat((ids, ids+m)), torch.cat((w, w)), torch.cat((sc, sc+n)))
        graph, distances = build_e4(*args, return_geodesic=True)
        self.assertTrue(torch.isinf(distances[:m, m:]).all())
        self.assertTrue(torch.isfinite(graph.edge_weights).all())
        self.assertEqual(graph.metadata['surface_proxy_component_sizes'], [m, m])
        self.assertEqual(graph.metadata['cross_component_bridges_added'], 0)
        edges = graph.edge_indices
        self.assertTrue(torch.equal(edges[0]//m, edges[1]//m))
        fixed, weights, _, failed, _ = repair_gaussian_k4_minimal(
            args[0], args[1], args[2], args[3], edges)
        self.assertFalse(failed.any())
        adj = _dense_adjacency(edges, 2*m)
        two = adj | (adj.float() @ adj.float() > 0)
        two.fill_diagonal_(True)
        grown = connected_growth(fixed, adj, two, torch.cdist(args[0], args[1]).square())
        self.assertTrue((grown[:n] < m).all())
        self.assertTrue((grown[n:] >= m).all())
        self.assertTrue(torch.isfinite(warm_start_prior(
            torch.cdist(args[0], args[1]).square(), grown, weights)).all())

    def test_surface_uses_columns_13_to_16_and_shared_main_k4(self):
        xyz = torch.zeros(20, 3)
        k4 = torch.tensor([[0, 1, 2, 3]] * 16 + [[4, 5, 6, 7]] * 4)
        candidates = torch.arange(20)[:, None].expand(-1, 16).clone()
        candidates[0, 12:] = torch.tensor([1, 2, 3, 16])
        edges, overlap = build_gaussian_surface(xyz, candidates, k4)
        self.assertEqual(edges.T.tolist(), [[0, 1], [0, 2], [0, 3]])
        self.assertTrue(torch.equal(overlap, torch.tensor([4, 4, 4])))

    def test_rejects_legacy_or_truncated_neighbor_arrays(self):
        xyz, _, k4, _, sc16 = fixture()
        for invalid in (sc16[:, :12], sc16.repeat(1, 7)[:, :99]):
            with self.assertRaisesRegex(ValueError, 'all 16'):
                build_gaussian_surface(xyz, invalid, k4)
        with self.assertRaisesRegex(RuntimeError, 'Legacy static-reference M2'):
            build_m2(None, None, None)

    def test_dijkstra_six_neighbors_are_symmetrized(self):
        xyz, nodes, k4, weights, sc16 = fixture()
        graph, geodesic = build_e4(xyz, nodes, k4, weights, sc16, return_geodesic=True)
        adjacency = _dense_adjacency(graph.edge_indices, len(nodes))
        nearest = geodesic.topk(6, largest=False).indices
        self.assertTrue(adjacency[torch.arange(len(nodes))[:, None], nearest].all())
        self.assertTrue(torch.equal(adjacency, adjacency.T))
        self.assertTrue((graph.degree >= 6).all())
        self.assertTrue(torch.isfinite(graph.edge_weights).all())
        self.assertEqual(graph.metadata['gaussian_candidate_k'], 16)

    def test_k4_repair_preserves_compatible_rows_and_input(self):
        nodes = torch.stack((torch.arange(8), torch.zeros(8), torch.zeros(8)), 1).float()
        edges = torch.stack((torch.arange(7), torch.arange(1, 8)))
        edges = torch.cat((edges, torch.tensor([[0], [3]])), 1)
        xyz = torch.tensor([[1.5, 0., 0.], [1.1, 0., 0.]])
        original = torch.tensor([[0, 1, 2, 3], [0, 2, 4, 6]])
        weights = torch.tensor([[.1, .4, .3, .2], [.4, .3, .2, .1]])
        saved_ids, saved_weights = original.clone(), weights.clone()
        ids, w, changed, fallback, _ = repair_gaussian_k4_minimal(xyz, nodes, original, weights, edges)
        self.assertTrue(torch.equal(original, saved_ids))
        self.assertTrue(torch.equal(weights, saved_weights))
        self.assertTrue(torch.equal(ids[0], original[0]))
        self.assertTrue(torch.equal(w[0], weights[0]))
        self.assertEqual(changed.tolist(), [False, True])
        self.assertFalse(fallback.any())
        self.assertTrue(k4_topology_tensors(ids, edges, len(nodes))['connected'].all())

    def test_g3_uses_16_train_times_and_does_not_modify_sc16(self):
        xyz, nodes, ids, weights, sc16 = fixture()
        state = dict(sc16_idx=sc16, w_surf=torch.full_like(sc16, 1 / 16, dtype=torch.float),
                     sigma8_squared=torch.ones(len(xyz)))
        frozen = {key: value.clone() for key, value in state.items()}
        queried = []
        model = SimpleNamespace(
            _xyz=xyz, args=SimpleNamespace(), sc16_state=state,
            deformation_graph=SimpleNamespace(node_xyz=nodes, gaussian_node_indices=ids,
                                               gaussian_node_weights=weights))

        def motion(time):
            queried.append(float(time))
            return nodes + float(time) * nodes.square()

        def initialize(path):
            payload = torch.load(path, weights_only=True)
            model.deformation_graph.gaussian_node_indices = payload['graph_k4_indices']
            model.deformation_graph.gaussian_node_weights = payload['graph_k4_weights']

        model.node_positions_at_time = motion
        model.initialize_graph_forward = initialize
        model.add_graph_residual_optimizer_group = lambda: None
        cameras = [SimpleNamespace(time=i / 31, image_name=f'train_{i}') for i in range(31, -1, -1)]
        with tempfile.TemporaryDirectory() as directory:
            build_g3(model, cameras, Path(directory))
            payload = torch.load(Path(directory) / 'setup/g3.pth', weights_only=True)
        self.assertEqual(len(queried), 16)
        self.assertEqual(queried, sorted(queried))
        self.assertEqual(queried[0], 0.)
        self.assertEqual(queried[-1], 1.)
        self.assertTrue((payload['trajectory_gated_edge_weights'] <= payload['surface_edge_weights'] + 1e-12).all())
        self.assertTrue(all(torch.equal(state[key], value) for key, value in frozen.items()))
        self.assertTrue(payload['audit']['SC16_unchanged'])

    def test_g3_decoder_insertion_is_exact_zero_shock(self):
        _, nodes, _, _, _ = fixture()
        edges = torch.stack((torch.arange(len(nodes)-1), torch.arange(1, len(nodes))))
        module = GraphMotionResidual(nodes, edges, torch.ones(edges.shape[1]), mode='g3')
        displacement = torch.randn_like(nodes, requires_grad=True)
        _, residual = module(displacement)
        self.assertTrue(torch.equal(residual, torch.zeros_like(displacement)))
        residual.square().sum().backward()
        self.assertTrue(torch.isfinite(displacement.grad).all())


class J8AndU8Tests(unittest.TestCase):
    def test_j8_growth_preserves_k4_and_all_new_nodes_connect(self):
        # Complete graph makes every candidate available; selection still follows score.
        adjacency = ~torch.eye(12, dtype=torch.bool)
        original = torch.tensor([[0, 1, 2, 3], [8, 9, 10, 11]])
        score = torch.arange(12).float()[None].expand(2, -1).clone()
        selected = connected_growth(original, adjacency, torch.ones_like(adjacency), score)
        self.assertTrue(torch.equal(selected[:, :4], original))
        for row in selected:
            self.assertEqual(len(row.unique()), 8)
            for i in range(4, 8):
                self.assertTrue(adjacency[row[i], row[:i]].any())
        self.assertEqual(selected[0, 4:].tolist(), [4, 5, 6, 7])
        weights = torch.tensor([[.4, .3, .2, .1], [.1, .2, .3, .4]])
        prior = warm_start_prior(score, selected, weights)
        self.assertTrue(torch.allclose(prior.sum(1), torch.ones(2)))
        self.assertTrue((prior[:, 4:].sum(1) <= .2 + 1e-7).all())
        self.assertTrue(torch.allclose(prior[:, :4] / prior[:, :4].sum(1, keepdim=True), weights))

        initial = torch.cat((weights, torch.zeros_like(weights)), 1)
        skinning = AdaptiveSkinning(selected, initial, prior, learned=True)
        skinning.set_iteration(5000)
        self.assertTrue(torch.allclose(skinning.weights(), initial))
        skinning.set_iteration(5500)
        self.assertTrue(torch.allclose(skinning.weights(), (initial + prior) / 2))
        skinning.set_iteration(6000)
        self.assertTrue(torch.allclose(skinning.weights(), prior))
        with torch.no_grad():
            skinning.delta[:, 0].add_(.3)
        kl = skinning.kl()
        self.assertGreater(float(kl.detach()), 0.)
        kl.backward()
        self.assertTrue(torch.isfinite(skinning.delta.grad).all())

    def test_intrinsic_strain_ignores_rigid_motion(self):
        xyz = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        edges = torch.combinations(torch.arange(4), 2).T
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        positions = torch.stack((xyz, xyz @ rotation.T + torch.tensor([5., -2., 3.])))
        stretch, bend, _, _ = intrinsic_strain(xyz, positions, edges)
        self.assertLess(float(stretch.max()), 1e-6)
        self.assertLess(float(bend.max()), 1e-6)
        distorted = positions.clone()
        distorted[1, 1] += torch.tensor([.3, .2, 0.])
        changed_stretch, changed_bend, _, _ = intrinsic_strain(xyz, distorted, edges)
        self.assertGreater(float(changed_stretch.max()), .01)
        self.assertGreater(float(changed_bend.max()), .01)

    def test_u8_zero_shock_ramp_handshake_and_learning_gradient(self):
        module = HarmonicNodes(40, 'cpu', True, 1)
        module.insert([dict(rows=torch.arange(32), weights=torch.linspace(.1, 1., 32),
                            parent=0, position=torch.zeros(3), trust_radius=.35)])
        for k in (10000, 10250, 10500):
            module.iteration.fill_(k)
            self.assertTrue(torch.equal(module.correction(.4), torch.zeros(40, 3)))
        module.correction(.4).sum().backward()
        self.assertTrue(torch.isfinite(module.coefficients.grad).all())
        self.assertGreater(float(module.coefficients.grad.abs().sum()), 0.)
        module.iteration.fill_(10000)
        self.assertTrue(torch.equal(module.micro_factor(), torch.ones(40, 1)))
        module.iteration.fill_(10250)
        self.assertTrue(torch.allclose(module.micro_factor(), 1 - .25 * module.influence[:, None]))
        module.iteration.fill_(10500)
        self.assertTrue(torch.allclose(module.micro_factor(), 1 - .5 * module.influence[:, None]))
        with torch.no_grad():
            module.coefficients.fill_(100.)
        self.assertLessEqual(float(module.translations(.4).detach().norm(dim=-1).max()), .35 + 1e-6)


if __name__ == '__main__':
    unittest.main()
