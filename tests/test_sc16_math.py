"""Independent numerical checks for the fixed SC16 graph and EMA M2 loss.

Run with: python -m unittest discover -s tests -p 'test_sc16_math.py' -v
"""

from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.sc16 import (
    build_coarse_euc16,
    build_pca48_sc16,
    compute_coarse_euc16_loss,
    compute_sc16_m2_loss,
    update_sc16_ema,
)


def fixture(count=83):
    rng = np.random.default_rng(1783)
    points = rng.normal(size=(count, 3)) * np.array([1.0, 0.7, 0.1])
    nodes = np.array([rng.choice(9, size=4, replace=False) for _ in points])
    weights = rng.uniform(0.1, 1.0, size=(count, 4))
    weights /= weights.sum(axis=1, keepdims=True)
    return torch.from_numpy(points), torch.from_numpy(nodes), torch.from_numpy(weights)


def reference_sc16(xyz, nodes, weights):
    """Small all-pairs NumPy reference, independent of cKDTree/torch code."""
    points, ids, idw = xyz.numpy(), nodes.numpy(), weights.numpy()
    result_ids, result_weights, result_sigmas = [], [], []
    for i, center in enumerate(points):
        sqdist = np.sum((points - center) ** 2, axis=1)
        sqdist[i] = np.inf
        candidates = np.argsort(sqdist)[:48]
        pca_points = points[candidates[:16]]
        centered = pca_points - pca_points.mean(axis=0)
        _, vectors = np.linalg.eigh(centered.T @ centered / 16.0)
        normal = vectors[:, 0]
        overlap = []
        for j in candidates:
            support = 0.0
            for p, wp in zip(ids[i], idw[i]):
                for q, wq in zip(ids[j], idw[j]):
                    if p == q:
                        support += np.sqrt(wp * wq)
            overlap.append(np.clip(support, 0.0, 1.0))
        factor = 0.2 + 0.8 * np.array(overlap)
        delta = points[candidates] - center
        euc_sq = np.sum(delta ** 2, axis=1)
        cost = euc_sq + 3.0 * (delta @ normal) ** 2
        selected = np.argsort(cost / factor ** 2)[:16]
        sigma = max(np.sort(euc_sq[selected])[7], 1e-12)
        logits = np.log(factor[selected]) - cost[selected] / (2.0 * sigma)
        exp = np.exp(logits - logits.max())
        result_ids.append(candidates[selected])
        result_weights.append(exp / exp.sum())
        result_sigmas.append([sigma])
    return np.array(result_ids), np.array(result_weights), np.array(result_sigmas)


class SC16MathTests(unittest.TestCase):
    def test_pca48_selection_bandwidth_and_weights_match_independent_reference(self):
        xyz, ids, weights = fixture()
        state = build_pca48_sc16(xyz, ids, weights, chunk_size=11)
        expected_ids, expected_weights, expected_sigma = reference_sc16(xyz, ids, weights)
        np.testing.assert_array_equal(state["sc16_idx"].numpy(), expected_ids)
        np.testing.assert_allclose(state["w_surf"].numpy(), expected_weights, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(state["sigma8_squared"].numpy(), expected_sigma, rtol=1e-12)
        torch.testing.assert_close(state["w_surf"].sum(dim=1), torch.ones(len(xyz), dtype=xyz.dtype))
        torch.testing.assert_close(state["x_ema"], xyz, rtol=0, atol=0)
        self.assertNotEqual(state["x_ema"].data_ptr(), xyz.data_ptr())
        self.assertEqual(state["ema_updates"], 0)
        self.assertEqual(set(state), {"sc16_idx", "w_surf", "sigma8_squared", "x_ema", "ema_updates"})

    def test_chunking_does_not_change_graph(self):
        xyz, ids, weights = fixture()
        a = build_pca48_sc16(xyz, ids, weights, chunk_size=9)
        b = build_pca48_sc16(xyz, ids, weights, chunk_size=100)
        for key in ("sc16_idx", "w_surf", "sigma8_squared"):
            torch.testing.assert_close(a[key], b[key], rtol=1e-12, atol=1e-12)

    def test_duplicate_points_exclude_self_and_have_finite_bandwidth(self):
        xyz = torch.zeros(65, 3)
        ids = torch.arange(4).expand(65, -1)
        weights = torch.full((65, 4), 0.25)
        euc = build_coarse_euc16(xyz)
        state = build_pca48_sc16(xyz, ids, weights, chunk_size=13)
        for graph in (euc, state["sc16_idx"]):
            self.assertFalse(bool((graph == torch.arange(65)[:, None]).any()))
            self.assertTrue(all(len(set(row.tolist())) == 16 for row in graph))
        torch.testing.assert_close(state["w_surf"], torch.full((65, 16), 1 / 16), rtol=0, atol=0)
        torch.testing.assert_close(state["sigma8_squared"], torch.full((65, 1), 1e-12), rtol=0, atol=0)

    def test_coarse_formula_and_gradient_match(self):
        xyz, _, _ = fixture()
        xyz.requires_grad_()
        euc = build_coarse_euc16(xyz)
        pairwise = torch.cdist(xyz.detach(), xyz.detach()).square()
        pairwise.fill_diagonal_(float("inf"))
        expected_ids = pairwise.topk(k=16, largest=False).indices
        torch.testing.assert_close(euc, expected_ids)
        with patch("utils.sc16._LOSS_CHUNK_SIZE", 13):
            loss = compute_coarse_euc16_loss(xyz, euc)
        expected = 0.01 * (xyz - xyz[euc].mean(dim=1)).square().sum(dim=1).mean()
        torch.testing.assert_close(loss, expected)
        actual_grad = torch.autograd.grad(loss, xyz)[0]
        expected_grad = torch.autograd.grad(expected, xyz)[0]
        torch.testing.assert_close(actual_grad, expected_grad)
        self.assertTrue(bool(torch.isfinite(actual_grad).all()))

    def test_m2_formula_and_all_three_gradients_match(self):
        initial, ids, weights = fixture()
        state = build_pca48_sc16(initial, ids, weights, chunk_size=20)
        generator = torch.Generator().manual_seed(52)
        xyz = (initial + torch.randn(initial.shape, generator=generator, dtype=initial.dtype) * 0.03).requires_grad_()
        node = torch.randn(initial.shape, generator=generator, dtype=initial.dtype, requires_grad=True)
        micro = torch.randn(initial.shape, generator=generator, dtype=initial.dtype, requires_grad=True)
        with patch("utils.sc16._LOSS_CHUNK_SIZE", 13):
            loss, metrics = compute_sc16_m2_loss(xyz, node, micro, state)
        graph, w, anchor = state["sc16_idx"], state["w_surf"], state["x_ema"]
        current_edges = xyz[:, None] - xyz[graph]
        anchor_edges = anchor[:, None] - anchor[graph]
        canon_expected = ((w[:, :, None] * (current_edges - anchor_edges)).sum(dim=1) ** 2).sum(dim=1).mean()
        node_expected = (w * (node[:, None] - node[graph]).square().sum(dim=-1)).sum(dim=1).mean()
        micro_expected = (w * (micro[:, None] - micro[graph]).square().sum(dim=-1)).sum(dim=1).mean()
        expected = 0.01 * (canon_expected + node_expected + micro_expected)
        torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-14)
        for key, value in zip(("E_canon", "E_node", "E_micro"), (canon_expected, node_expected, micro_expected)):
            torch.testing.assert_close(metrics[key], value.detach())
            self.assertFalse(metrics[key].requires_grad)
        actual_grads = torch.autograd.grad(loss, (xyz, node, micro))
        reference_grads = torch.autograd.grad(expected, (xyz, node, micro))
        for actual, reference in zip(actual_grads, reference_grads):
            torch.testing.assert_close(actual, reference, rtol=1e-11, atol=1e-13)
            self.assertTrue(bool(torch.isfinite(actual).all()))

    def test_canonical_anchor_penalty_is_translation_invariant(self):
        xyz, ids, weights = fixture()
        state = build_pca48_sc16(xyz, ids, weights)
        shifted = (xyz + xyz.new_tensor([0.2, -0.7, 0.4])).requires_grad_()
        loss, metrics = compute_sc16_m2_loss(shifted, None, None, state)
        self.assertLess(float(loss.detach()), 1e-28)
        self.assertEqual(float(metrics["E_node"]), 0.0)
        self.assertEqual(float(metrics["E_micro"]), 0.0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(shifted.grad).all()))

    def test_ema_order_guards_and_cold_reload_preserve_anchor(self):
        xyz, ids, weights = fixture()
        state = build_pca48_sc16(xyz.requires_grad_(), ids, weights)
        frozen = {k: state[k].clone() for k in ("sc16_idx", "w_surf", "sigma8_squared")}
        post_adam = xyz.detach() + 0.1
        update_sc16_ema(post_adam, state, fine_iteration=1)
        torch.testing.assert_close(state["x_ema"], xyz.detach() * 0.998 + post_adam * 0.002)
        self.assertFalse(state["x_ema"].requires_grad)
        self.assertEqual(state["ema_updates"], 1)
        first_anchor = state["x_ema"].clone()
        for bad_iteration in (1, 3):
            with self.assertRaises(RuntimeError):
                update_sc16_ema(post_adam, state, fine_iteration=bad_iteration)
            torch.testing.assert_close(state["x_ema"], first_anchor, rtol=0, atol=0)
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        restored = torch.load(stream, map_location="cpu", weights_only=True)
        self.assertEqual(restored["ema_updates"], 1)
        torch.testing.assert_close(restored["x_ema"], first_anchor, rtol=0, atol=0)
        update_sc16_ema(post_adam, restored, fine_iteration=2)
        self.assertEqual(restored["ema_updates"], 2)
        for key, value in frozen.items():
            torch.testing.assert_close(restored[key], value, rtol=0, atol=0)

    def test_invalid_inputs_fail_before_state_mutation(self):
        xyz, ids, weights = fixture()
        with self.assertRaises(ValueError):
            build_coarse_euc16(xyz[:16])
        with self.assertRaises(ValueError):
            build_pca48_sc16(xyz[:48], ids[:48], weights[:48])
        bad_xyz = xyz.clone()
        bad_xyz[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            build_coarse_euc16(bad_xyz)
        with self.assertRaises(ValueError):
            build_pca48_sc16(xyz, ids, weights * 2)
        duplicate_ids = ids.clone()
        duplicate_ids[0, 1] = duplicate_ids[0, 0]
        with self.assertRaises(ValueError):
            build_pca48_sc16(xyz, duplicate_ids, weights)
        state = build_pca48_sc16(xyz, ids, weights)
        with self.assertRaises(ValueError):
            update_sc16_ema(bad_xyz, state, fine_iteration=1)
        self.assertEqual(state["ema_updates"], 0)
        torch.testing.assert_close(state["x_ema"], xyz, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
