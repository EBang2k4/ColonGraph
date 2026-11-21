"""Dataset-independent SC16_v5 schedules, depth losses and TRAIN sampler."""
import math
import random
import numpy as np
import torch


def ramp(k, start, end):
    return min(1., max(0., (k - start) / (end - start)))


def rgb_weights(k, gamma_metric=0.):
    if gamma_metric == 1.:
        return .8, .15, 3.
    t = ramp(k, 10000, 30000)
    return .8 - .55 * t, .2, 2. + 8. * t


def depth_weights(k, gamma_metric):
    if gamma_metric not in (0., 1.):
        raise ValueError('gamma_metric must be binary')
    if gamma_metric == 1.:
        alpha = ramp(k, 6000, 10000)
        return .25, .30 * alpha, .05 * alpha
    return (.25 if gamma_metric else .25 - .245 * ramp(k, 8000, 22000),
            gamma_metric * .30 * ramp(k, 2000, 5000), gamma_metric * .10)


def valid_depth(gt, pred=None):
    valid = torch.isfinite(gt) & (gt > 0) & (gt < 1e9)
    return valid if pred is None else valid & torch.isfinite(pred)


def depth_terms(pred, gt, k, gamma_metric, coarse=False):
    valid = valid_depth(gt, pred)
    zero = pred.sum() * 0
    if not valid.any():
        return zero, dict(depth_normalized=zero, depth_raw=zero, depth_tail90=zero)
    p, d = pred[valid], gt[valid]
    # Keep the v4 normalized-depth convention and native-coordinate raw scale.
    pmax, dmax = p.max().clamp_min(1e-6), d.max().clamp_min(1e-6)
    nw, rw, tw = (.25, 0., 0.) if coarse else depth_weights(k, gamma_metric)
    norm = nw * ((p / pmax).clamp(0, 1) - (d / dmax).clamp(0, 1)).abs().mean()
    error = (p - d).abs() / dmax
    raw = rw * torch.sqrt(error.square() + 1e-8).mean() if rw else zero
    tail = zero
    if tw:
        # Detached quantiles select the 90th--99th percentile; selected errors
        # remain differentiable. Exclude the extreme 1%, not the full upper tail.
        lo, hi = torch.quantile(error.detach(), error.new_tensor([.90, .99]))
        selected = (error.detach() >= lo) & (error.detach() <= hi)
        tail = tw * error[selected].mean() if selected.any() else zero
    return norm + raw + tail, dict(depth_normalized=norm, depth_raw=raw, depth_tail90=tail)


def disk_flatness(log_scale_dynamic, gamma_metric=0.):
    return (.0005 if gamma_metric == 1. else .001) * torch.exp(2 * log_scale_dynamic.min(dim=-1).values).mean()


@torch.no_grad()
def observation_gate(count):
    count = count.float()
    q90 = torch.quantile(count, .90)
    return (count / q90.clamp_min(1e-8)).clamp(0, 1), float(q90)


def scale_gate_statistics(predictions, targets, aggregation='median'):
    """Global median scale + median per-view relative error after median alignment.

    TRAIN-only heuristic, not proof of calibrated multi-view depth. Per-view
    medians align shape for the error test; the pooled ratio tests native scale.
    """
    if not predictions or len(predictions) != len(targets):
        raise ValueError('Need paired TRAIN depth arrays')
    errors = []
    for p, d in zip(predictions, targets):
        p, d = np.asarray(p, dtype=np.float64), np.asarray(d, dtype=np.float64)
        if not len(p) or len(p) != len(d) or not np.isfinite(p).all() or not np.isfinite(d).all():
            raise ValueError('Invalid gate observations')
        pm, dm = np.median(p), np.median(d)
        if pm <= 0 or dm <= 0:
            errors.append(float('inf'))
        else:
            errors.append(float(np.mean(np.abs(p / pm - d / dm) / np.maximum(d / dm, 1e-6))))
    ratio = float(np.median(np.concatenate(predictions)) / np.median(np.concatenate(targets)))
    if aggregation not in ('mean', 'median'):
        raise ValueError('Gate aggregation must be mean or median across TRAIN frames')
    error = float(np.mean(errors) if aggregation == 'mean' else np.median(errors))
    return dict(gamma_metric=float(.5 <= ratio <= 2. and error < .50),
                scale_ratio=ratio, median_normalized_relative_error=error,
                aggregation=aggregation, mean_relative_error=float(np.mean(errors)),
                median_relative_error=float(np.median(errors)),
                gamma_mean=float(.5 <= ratio <= 2. and np.mean(errors) < .50),
                gamma_median=float(.5 <= ratio <= 2. and np.median(errors) < .50),
                per_view_relative_error=errors, scale_range=[.5, 2.], relative_error_threshold=.50)


class FrameLossSampler:
    """50% uniform / 50% clipped RGB-error EMA, activated strictly after 2k.

    EMA decay=.95. Unseen frames use the current seen-frame mean. Clipping is
    applied to residual weights before renormalization at 2.5x their mean.
    """
    def __init__(self, names, decay=.95):
        if not names or len(set(names)) != len(names):
            raise ValueError('TRAIN frame names must be nonempty and unique')
        self.names = list(names)
        self.decay = decay
        self.ema = np.zeros(len(names), dtype=np.float64)
        self.count = np.zeros(len(names), dtype=np.int64)

    def probabilities(self, k):
        n = len(self.names)
        if k <= 2000 or not self.count.any():
            return np.full(n, 1 / n)
        seen = self.count > 0
        values = np.where(seen, self.ema, self.ema[seen].mean()).clip(1e-12)
        weights = np.minimum(values, 2.5 * values.mean())
        return .5 / n + .5 * weights / weights.sum()

    def choose(self, k, rng=random):
        return rng.choices(range(len(self.names)), weights=self.probabilities(k), k=1)[0]

    def update(self, index, value):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Frame RGB MSE must be finite and nonnegative')
        self.ema[index] = value if not self.count[index] else self.decay*self.ema[index]+(1-self.decay)*value
        self.count[index] += 1

    def payload(self):
        return dict(names=self.names, decay=self.decay, ema=self.ema.copy(), count=self.count.copy())

    @classmethod
    def from_payload(cls, state):
        obj = cls(state['names'], state['decay'])
        obj.ema = np.asarray(state['ema']).copy()
        obj.count = np.asarray(state['count']).copy()
        return obj
