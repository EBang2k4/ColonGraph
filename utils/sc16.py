"""Fixed PCA48 SC-16 support and the EMA self-anchored M2 regularizer.

Build Euc16 before Coarse100 and SC16 exactly once after Coarse100/main K4.
The graph and surface weights stay frozen; only ``x_ema`` changes during fine
training, once immediately after each optimizer step. No static reference
edges or camera-dependent surface normals are used.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from scipy.spatial import cKDTree


_LOSS_CHUNK_SIZE = 16384


def _validate_xyz(xyz: torch.Tensor, minimum_points: int = 1) -> None:
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not xyz.is_floating_point():
        raise ValueError("XYZ must be a floating tensor of shape (N, 3)")
    if xyz.shape[0] < minimum_points:
        raise ValueError("Expected at least %d points, got %d" % (minimum_points, xyz.shape[0]))
    if not bool(torch.isfinite(xyz).all()):
        raise ValueError("XYZ contains NaN or infinity")


def _query_excluding_self(
    tree: cKDTree, pts: np.ndarray, start: int, end: int, count: int
) -> np.ndarray:
    """Keep KD-tree distance order even when ties displace self from column 0.

    With duplicate points, the point itself can occur anywhere in the query,
    or be absent entirely. In the latter case the first ``count`` neighbors
    are already valid. The dataset has at least ``count + 1`` points.
    """
    _, raw = tree.query(pts[start:end], k=count + 1, eps=0.0, workers=-1)
    is_self = raw == np.arange(start, end, dtype=np.int64)[:, None]
    self_column = np.where(is_self.any(axis=1), is_self.argmax(axis=1), count + 1)
    columns = np.arange(count)[None, :]
    columns = columns + (columns >= self_column[:, None])
    return np.take_along_axis(raw, columns, axis=1)


@torch.no_grad()
def build_coarse_euc16(xyz: torch.Tensor) -> torch.Tensor:
    """Exact CPU cKDTree k=17 query, excluding self, before Coarse100."""
    _validate_xyz(xyz, minimum_points=17)
    pts = xyz.detach().cpu().to(torch.float64).numpy()
    tree = cKDTree(pts)
    result = torch.empty((len(pts), 16), dtype=torch.long, device=xyz.device)
    for start in range(0, len(pts), 32768):
        end = min(start + 32768, len(pts))
        neighbors = _query_excluding_self(tree, pts, start, end, 16)
        result[start:end] = torch.from_numpy(neighbors).to(xyz.device)
    return result


def compute_coarse_euc16_loss(
    xyz: torch.Tensor, euc16_idx: torch.Tensor, weight: float = 0.01
) -> torch.Tensor:
    """weight * mean_i ||x_i - mean_{j in Euc16(i)} x_j||²."""
    if euc16_idx.shape != (xyz.shape[0], 16):
        raise ValueError("Euc16 indices must have shape (N, 16)")
    energy = xyz.new_zeros(())
    for start in range(0, xyz.shape[0], _LOSS_CHUNK_SIZE):
        end = min(start + _LOSS_CHUNK_SIZE, xyz.shape[0])
        neighbors = xyz[euc16_idx[start:end]].mean(dim=1)
        energy = energy + (xyz[start:end] - neighbors).square().sum()
    return weight * energy / xyz.shape[0]


@torch.no_grad()
def build_pca48_sc16(
    xyz_postcoarse: torch.Tensor,
    k4_idx: torch.Tensor,
    k4_weights: torch.Tensor,
    chunk_size: int = 32768,
) -> dict:
    """Construct fixed PCA48 SC16 and initialize the post-coarse EMA anchor.

    Only each chunk's 48 candidates is moved to the training device. The full
    candidate graph and a (N, 48, 4, 4) support-overlap tensor are never kept.
    Input K4 IDs must be distinct within each row; IDW weights must be finite,
    nonnegative, normalized, and on the same device as XYZ.
    """
    _validate_xyz(xyz_postcoarse, minimum_points=49)
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    device = xyz_postcoarse.device
    n_points = xyz_postcoarse.shape[0]
    if k4_idx.shape != (n_points, 4) or k4_weights.shape != (n_points, 4):
        raise ValueError("Main geometry K4 indices/weights must have shape (N, 4)")
    if k4_idx.device != device or k4_weights.device != device:
        raise ValueError("XYZ and main K4 tensors must share a device")
    if k4_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("K4 indices must be integer tensors")
    if bool((k4_idx < 0).any()) or bool((k4_idx.sort(dim=1).values.diff(dim=1) == 0).any()):
        raise ValueError("Each K4 row must contain four distinct nonnegative node IDs")
    if not k4_weights.is_floating_point() or not bool(torch.isfinite(k4_weights).all()):
        raise ValueError("K4 weights must be finite floating values")
    if bool((k4_weights < 0).any()) or not torch.allclose(
        k4_weights.sum(dim=1), k4_weights.new_ones(n_points), atol=1e-5, rtol=1e-5
    ):
        raise ValueError("K4 weights must be nonnegative and normalized per point")

    # float64 inputs keep their precision for numerical audits; training uses
    # float32. Low-precision inputs are promoted for PCA and weight stability.
    dtype = torch.float64 if xyz_postcoarse.dtype == torch.float64 else torch.float32
    xyz = xyz_postcoarse.detach().to(dtype)
    sqrt_weights = k4_weights.detach().to(dtype).sqrt()
    pts = xyz_postcoarse.detach().cpu().to(torch.float64).numpy()
    tree = cKDTree(pts)
    sc16_idx = torch.empty((n_points, 16), dtype=torch.long, device=device)
    w_surf = torch.empty((n_points, 16), dtype=dtype, device=device)
    sigma8_squared = torch.empty((n_points, 1), dtype=dtype, device=device)

    for start in range(0, n_points, chunk_size):
        end = min(start + chunk_size, n_points)
        candidates = torch.from_numpy(
            _query_excluding_self(tree, pts, start, end, 48)
        ).to(device=device, dtype=torch.long)

        # PCA on the first 16 Euclidean neighbors; exclude the center point.
        points16 = xyz[candidates[:, :16]]
        centered = points16 - points16.mean(dim=1, keepdim=True)
        covariance = centered.transpose(1, 2).matmul(centered) / 16.0
        _, eigenvectors = torch.linalg.eigh(covariance)
        normals = eigenvectors[:, :, 0]

        # Bhattacharyya overlap on shared main-K4 node IDs. The small loop over
        # four supports avoids a B x 48 x 4 x 4 float allocation.
        candidate_nodes = k4_idx[candidates]
        candidate_weights = sqrt_weights[candidates]
        overlap = xyz.new_zeros((end - start, 48))
        for support in range(4):
            same_node = candidate_nodes == k4_idx[start:end, support, None, None]
            overlap.add_((same_node * candidate_weights).sum(dim=-1)
                         * sqrt_weights[start:end, support, None])
        overlap.clamp_(0.0, 1.0)

        delta = xyz[candidates] - xyz[start:end, None, :]
        euclidean_squared = delta.square().sum(dim=-1)
        normal_component = (delta * normals[:, None, :]).sum(dim=-1)
        tangent_cost = euclidean_squared + 3.0 * normal_component.square()
        support_factor = 0.2 + 0.8 * overlap
        score = tangent_cost / support_factor.square()
        selected = score.topk(k=16, dim=1, largest=False, sorted=True).indices
        selected_cost = tangent_cost.gather(1, selected)
        selected_euclidean = euclidean_squared.gather(1, selected)
        selected_support = support_factor.gather(1, selected)
        sigma8 = selected_euclidean.sort(dim=1).values[:, 7:8].clamp_min(1e-12)
        logits = selected_support.log() - selected_cost / (2.0 * sigma8)
        weights = logits.softmax(dim=1)
        if not bool(torch.isfinite(weights).all()) or not bool(torch.isfinite(sigma8).all()):
            raise FloatingPointError("Nonfinite PCA48 SC16 weights or bandwidth")
        sc16_idx[start:end] = candidates.gather(1, selected)
        w_surf[start:end] = weights
        sigma8_squared[start:end] = sigma8

    return {
        "sc16_idx": sc16_idx,
        "w_surf": w_surf,
        "sigma8_squared": sigma8_squared,
        "x_ema": xyz_postcoarse.detach().clone(),
        "ema_updates": 0,
    }


def compute_sc16_m2_loss(
    xyz_canon: torch.Tensor,
    d_node: Optional[torch.Tensor],
    d_micro_eff: Optional[torch.Tensor],
    sc16_state: dict,
    weight: float = 0.01,
    coherence: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """EMA self-anchored M2 with frozen SC16, including both node layers.

    ``d_node`` is the actual macro + harmonic displacement and ``d_micro_eff``
    is micro displacement after its schedule, boundary mask, and handshake.
    Returned metrics are detached scalar tensors to avoid CUDA synchronization
    on every fine step. Materialize them only when logging.
    """
    indices = sc16_state["sc16_idx"]
    weights = sc16_state["w_surf"].detach()
    anchor = sc16_state["x_ema"].detach()
    n_points = xyz_canon.shape[0]
    if indices.shape != (n_points, 16) or weights.shape != indices.shape or anchor.shape != xyz_canon.shape:
        raise ValueError("SC16 buffers do not match canonical point count")
    for field in (d_node, d_micro_eff):
        if field is not None and field.shape != xyz_canon.shape:
            raise ValueError("M2 displacement fields must have shape (N, 3)")

    # Algebraically identical to subtracting the two edge differences, but
    # avoids materializing both current and EMA (N, 16, 3) edge arrays.
    drift = xyz_canon - anchor
    e_canon = xyz_canon.new_zeros(())
    e_node = xyz_canon.new_zeros(())
    e_micro = xyz_canon.new_zeros(())
    for start in range(0, n_points, _LOSS_CHUNK_SIZE):
        end = min(start + _LOSS_CHUNK_SIZE, n_points)
        idx = indices[start:end]
        w = weights[start:end]
        drift_edges = drift[start:end, None, :] - drift[idx]
        barycenter = (w[:, :, None] * drift_edges).sum(dim=1)
        e_canon = e_canon + barycenter.square().sum()
        if d_node is not None:
            diff = d_node[start:end, None, :] - d_node[idx]
            e_node = e_node + (w * diff.square().sum(dim=-1)).sum()
        if d_micro_eff is not None:
            diff = d_micro_eff[start:end, None, :] - d_micro_eff[idx]
            e_micro = e_micro + (w * diff.square().sum(dim=-1)).sum()

    e_canon, e_node, e_micro = e_canon / n_points, e_node / n_points, e_micro / n_points
    return weight * (coherence * (e_node + e_canon) + e_micro), {
        "E_node": e_node.detach(),
        "E_micro": e_micro.detach(),
        "E_canon": e_canon.detach(),
    }


@torch.no_grad()
def update_sc16_ema(
    xyz_canon: torch.Tensor,
    sc16_state: dict,
    eta: float = 0.002,
    *,
    fine_iteration: Optional[int] = None,
) -> None:
    """Update once after Adam; optional fine_iteration guards duplicate/skips.

    The iteration is the count of actual fine optimizer updates, starting at
    one, including any updates already restored from a checkpoint.
    """
    updates = int(sc16_state.get("ema_updates", 0))
    if fine_iteration is not None and fine_iteration != updates + 1:
        raise RuntimeError("EMA update order mismatch: got fine iteration %s, expected %d"
                           % (fine_iteration, updates + 1))
    if not math.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError("EMA eta must be finite and between zero and one")
    anchor = sc16_state["x_ema"]
    if anchor.shape != xyz_canon.shape or anchor.device != xyz_canon.device or anchor.dtype != xyz_canon.dtype:
        raise ValueError("EMA anchor must match canonical XYZ shape, device, and dtype")
    _validate_xyz(xyz_canon)
    if not bool(torch.isfinite(anchor).all()):
        raise ValueError("EMA anchor contains NaN or infinity")
    anchor.lerp_(xyz_canon.detach(), eta)
    sc16_state["ema_updates"] = updates + 1
