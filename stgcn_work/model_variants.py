#!/usr/bin/env python
"""Confidence-aware ST-GCN variants (B0 / C1 / C2) for the DsLMF project.

Only *uses* the official ST-GCN implementation in third_party/st-gcn
(net/st_gcn.py, net/utils/tgcn.py, net/utils/graph.py); that code is never
edited here.

Input contract (fixed by data/stgcn_dslmf_v2):
    x : (N, 4, T=8, V=14, M=1) float32, channels = [x_std, y_std, confidence, valid_mask]
    labels : integers 0..7

Variants
--------
B0 : official net.st_gcn.Model(in_channels=4, num_class=8,
     graph_args={'layout': 'crowdpose14'}, edge_importance_weighting=True),
     instantiated unchanged.
C1 : same backbone / parameters / state_dict keys as B0.  Every spatial graph
     convolution builds a per-sample, per-frame dynamic adjacency from the
     input reliability r = confidence * valid_mask:

         e[v, w]     = A_base[v, w] * sqrt(r_v * r_w)
         A_dyn[v, w] = e[v, w] / sum_u |e[u, w]|

     where A_base = self.A * edge_importance for the current layer and the
     sum runs over the *neighbour / source* axis v of every target node w.
     Columns with total weight <= eps become exactly zero (no NaN); other
     columns are L1-normalised (sum_v |A_dyn[v,w]| = 1, like the official
     column-stochastic normalize_digraph adjacency).  Consequently C1 with
     all reliabilities equal to 1 is exactly B0 (at edge_importance == 1).
     No new learnable parameters are added.
C2 : C1 plus a reliability-weighted global average pool over the final
     (T, V) feature map.  Reliability is projected to the current temporal
     length with an average over temporal bins (T=8 -> 4 -> 2 after the two
     stride-2 layers).  If a sample's total pooling weight is <= eps the
     pooling falls back to the plain (uniform) mean of the (T, V) map.
C1N / C2N (--reliability-normalized in tuning_v3)
     C1/C2 with the same input contract but a per-window normalised
     reliability rtilde replacing r in the dynamic adjacency (and C2
     pooling): m=valid_mask, r=m*conf, mu=mean(r over valid entries of the
     window), q=clip(r/(mu+eps), 0, 2.5), rtilde=m*(0.2+0.8*q).  No
     learnable gate is added.  reliability_mode='raw' is the default and
     leaves the original C1/C2 maths unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Make the official ST-GCN checkout importable without editing it.
_ROOT = Path(__file__).resolve().parents[1]
_STGCN_ROOT = _ROOT / 'third_party' / 'st-gcn'
if str(_STGCN_ROOT) not in sys.path:
    sys.path.insert(0, str(_STGCN_ROOT))

from net.st_gcn import Model  # noqa: E402  (official, unchanged)

NUM_CLASSES = 8
IN_CHANNELS = 4
NUM_NODES = 14
T_FRAMES = 8
M_INSTANCES = 1
GRAPH_ARGS = {'layout': 'crowdpose14'}
VARIANTS = ('B0', 'C1', 'C2')
DEFAULT_EPS = 1e-6
DEFAULT_NORM_AXIS = 'neighbor'
RELIABILITY_MODES = ('raw', 'normalized')


def reliability_from_input(x: torch.Tensor) -> torch.Tensor:
    """r = confidence * valid_mask from raw x (N,4,T,V,M) -> (N*M, T, V).

    Official Model.forward folds (N, M) into a single batch axis as
    ``x.view(N*M, C, T, V)`` (n major, m minor); the returned tensor follows
    the same ordering so it aligns with the graph-convolution activations.
    """
    if x.dim() != 5:
        raise ValueError(f'expected 5-D input (N,C,T,V,M), got shape {tuple(x.shape)}')
    if x.size(1) < 4:
        raise ValueError(
            f'variant needs 4 input channels [x_std,y_std,confidence,valid_mask], got {x.size(1)}'
        )
    n, _, t, v, m = x.shape
    r = (x[:, 2] * x[:, 3]).clamp_min(0.0)  # (N,T,V,M)
    return r.permute(0, 3, 1, 2).contiguous().view(n * m, t, v)


def normalized_reliability_from_input(x: torch.Tensor, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Per-window normalised reliability rtilde for C1N/C2N (tuning only).

    m = valid_mask, r = m * confidence, mu = mean(r over the valid entries of
    each window) = sum(r) / sum(m), q = clip(r / (mu + eps), 0, 2.5),
    rtilde = m * (0.2 + 0.8 * q).  The statistic is computed per window
    (per original sample N), never across the batch.  Output shape follows
    reliability_from_input: (N*M, T, V) with M folded into the batch axis.

    Degenerate cases: a window with no valid entries has mu=0 and rtilde=0
    everywhere; a window whose valid entries all have confidence 0 has
    mu=0 and rtilde=0.2*m (the finite floor).  For valid entries with a
    positive mean confidence rtilde lies in [0.2, 2.2].  No learnable
    parameter is introduced: rtilde simply replaces r in the C1/C2 dynamic
    adjacency and C2 pooling.
    """
    if x.dim() != 5:
        raise ValueError(f'expected 5-D input (N,C,T,V,M), got shape {tuple(x.shape)}')
    if x.size(1) < 4:
        raise ValueError(
            f'normalized reliability needs 4 input channels [x_std,y_std,confidence,valid_mask], got {x.size(1)}'
        )
    n, _, t, v, m = x.shape
    mask = x[:, 3].clamp(0.0, 1.0)
    conf = x[:, 2].clamp_min(0.0)
    r = mask * conf  # (N,T,V,M)
    count = mask.sum(dim=(1, 2, 3))  # (N,) valid entries per window
    mu = r.sum(dim=(1, 2, 3)) / count.clamp_min(1.0)
    mu = torch.where(count > 0, mu, torch.zeros_like(mu))
    q = torch.clamp(r / (mu[:, None, None, None] + float(eps)), 0.0, 2.5)
    rtilde = mask * (0.2 + 0.8 * q)
    return rtilde.permute(0, 3, 1, 2).contiguous().view(n * m, t, v)


def project_reliability(r: torch.Tensor, out_t: int) -> torch.Tensor:
    """Project (N,T,V) reliability to current temporal length ``out_t``.

    When a temporal stride shortens the sequence, each output frame gets the
    mean reliability of its temporal bin (F.adaptive_avg_pool1d).  For the
    fixed T=8 backbone this maps 8 -> 4 -> 2.
    """
    if out_t <= 0:
        raise ValueError(f'out_t must be positive, got {out_t}')
    if r.size(1) == out_t:
        return r
    rt = r.transpose(1, 2)  # (N,V,T)
    rt = F.adaptive_avg_pool1d(rt, out_t)
    return rt.transpose(1, 2)


def build_dynamic_adjacency(
    A_base: torch.Tensor,
    r: torch.Tensor,
    eps: float = DEFAULT_EPS,
    norm_axis: str = DEFAULT_NORM_AXIS,
) -> torch.Tensor:
    """Build the per-sample, per-frame dynamic adjacency used by C1 / C2.

    Args:
        A_base: (K, V, V) current adjacency = self.A * edge_importance.
        r: (N, T, V) non-negative reliability (confidence * valid_mask),
           N is the folded batch (N_batch * M).
        eps: tolerance; a normalisation denominator <= eps yields zero weights.
        norm_axis:
            'neighbor' (default) -- for every target node w normalise over the
                neighbour/source axis v: sum_v |A_dyn[v,w]| = 1.  This is the
                column-stochastic convention of the official adjacency and
                keeps A_dyn == A_base whenever all reliabilities are equal.
            'outgoing' -- literal row normalisation over w for every source v
                (sum_w |A_dyn[v,w]| = 1).  Note that r_v cancels analytically
                in this mode; kept only for ablation / diagnostics.

    Returns:
        A_dyn: (N, K, T, V, V), differentiable w.r.t. A_base (and r).
        e[v,w] = A_base[v,w] * sqrt(r_v * r_w); the numerator keeps the sign
        of A_base (edge importance can become negative during training) while
        the denominator uses absolute values so a near-zero signed sum cannot
        blow up or produce NaN.
    """
    if A_base.dim() != 3:
        raise ValueError(f'A_base must be (K,V,V), got {tuple(A_base.shape)}')
    if r.dim() != 3:
        raise ValueError(f'r must be (N,T,V), got {tuple(r.shape)}')
    k, v, v2 = A_base.shape
    if v != v2 or r.size(2) != v:
        raise ValueError(f'shape mismatch: A_base {tuple(A_base.shape)} r {tuple(r.shape)}')
    if norm_axis not in ('neighbor', 'outgoing'):
        raise ValueError(f"norm_axis must be 'neighbor' or 'outgoing', got {norm_axis!r}")

    r = r.to(device=A_base.device, dtype=A_base.dtype).clamp_min(0.0)
    s = torch.sqrt(r)  # (N,T,V)
    e = (
        A_base.unsqueeze(0).unsqueeze(2)          # (1,K,1,V,V)
        * s[:, None, :, :, None]                 # (N,1,T,V,1) source v
        * s[:, None, :, None, :]                 # (N,1,T,1,V) target w
    )  # (N,K,T,V,V)
    abs_e = e.abs()
    if norm_axis == 'neighbor':
        denom = abs_e.sum(dim=3, keepdim=True)   # sum over source/neighbour v
    else:
        denom = abs_e.sum(dim=4, keepdim=True)   # sum over targets w (row)
    safe = torch.where(denom > eps, denom, torch.ones_like(denom))
    a_dyn = e / safe
    a_dyn = torch.where(denom > eps, a_dyn, torch.zeros_like(a_dyn))
    return a_dyn.contiguous()


def _dynamic_st_gcn_forward(gcn: nn.Module, x: torch.Tensor, A_dyn: torch.Tensor) -> torch.Tensor:
    """Same maths as net.st_gcn.st_gcn.forward, with per-sample/frame A.

    Official spatial conv (ConvTemporalGraphical.forward):
        xk = conv(x).view(n, K, Cout, t, v); out = einsum('nkctv,kvw->nctw', xk, A)
    Here A is replaced by A_dyn (n, K, t, v, w) and the same einsum contracts
    the K spatial subsets and neighbour axis v.
    """
    res = gcn.residual(x)
    xk = gcn.gcn.conv(x)  # (n, K*Cout, t, v)
    n, kc, t, v = xk.size()
    k = gcn.gcn.kernel_size
    if kc % k != 0:
        raise RuntimeError(f'conv output channels {kc} not divisible by kernel_size {k}')
    xk = xk.view(n, k, kc // k, t, v)
    if tuple(A_dyn.shape) != (n, k, t, v, v):
        raise RuntimeError(
            f'A_dyn shape {tuple(A_dyn.shape)} does not match (n,K,t,v,v)={(n, k, t, v, v)}'
        )
    out = torch.einsum('nkctv,nktvw->nctw', xk, A_dyn)
    out = out.contiguous()
    x = gcn.tcn(out) + res
    return gcn.relu(x)


def reliable_global_pool(x: torch.Tensor, r: torch.Tensor, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Reliability-weighted average pool of x (N,C,T,V) -> (N,C).

    weights = r[n,t,v] (projected to the current T outside).  If the total
    weight of a sample is <= eps (e.g. all points invalid), the weights fall
    back to the uniform 1/(T*V) mean so the result is always finite.
    """
    if x.dim() != 4:
        raise ValueError(f'x must be (N,C,T,V), got {tuple(x.shape)}')
    n, c, t, v = x.shape
    if tuple(r.shape) != (n, t, v):
        raise ValueError(f'r shape {tuple(r.shape)} does not match (N,T,V)={(n, t, v)}')
    w = r.to(device=x.device, dtype=x.dtype).clamp_min(0.0)
    denom = w.sum(dim=(1, 2), keepdim=True)  # (N,1,1)
    positive = denom > eps
    uniform = torch.full_like(w, 1.0 / float(t * v))
    w_norm = torch.where(positive, w / torch.where(positive, denom, torch.ones_like(denom)), uniform)
    return (x * w_norm[:, None, :, :]).sum(dim=(2, 3))


class ConfidenceAwareSTGCN(Model):
    """Official ST-GCN backbone with dynamic reliability-aware graph edges.

    Subclasses the official Model only to reuse its exact __init__ (graph,
    data_bn, st_gcn_networks, edge_importance, fcn); no parameter is added,
    removed or renamed, so state_dict is fully compatible with B0.
    """

    def __init__(
        self,
        variant: str = 'C1',
        in_channels: int = IN_CHANNELS,
        num_class: int = NUM_CLASSES,
        graph_args: dict | None = None,
        edge_importance_weighting: bool = True,
        norm_axis: str = DEFAULT_NORM_AXIS,
        eps: float = DEFAULT_EPS,
        reliability_mode: str = 'raw',
        **kwargs,
    ):
        variant = str(variant).upper()
        if variant not in ('C1', 'C2'):
            raise ValueError(f'ConfidenceAwareSTGCN only implements C1/C2, got {variant!r}')
        if norm_axis not in ('neighbor', 'outgoing'):
            raise ValueError(f"norm_axis must be 'neighbor' or 'outgoing', got {norm_axis!r}")
        if reliability_mode not in RELIABILITY_MODES:
            raise ValueError(
                f'reliability_mode must be one of {RELIABILITY_MODES}, got {reliability_mode!r}'
            )
        if graph_args is None:
            graph_args = dict(GRAPH_ARGS)
        super().__init__(in_channels, num_class, graph_args, edge_importance_weighting, **kwargs)
        self.variant = variant
        self.norm_axis = norm_axis
        self.eps = float(eps)
        self.reliability_mode = str(reliability_mode)
        # diagnostics filled by forward(): list of (N,K,T,V,V) shapes per layer
        self.last_adjacency_shapes: list[tuple[int, ...]] | None = None
        self.last_reliability_t: list[int] | None = None

    def _normalise_input(self, x: torch.Tensor):
        n, c, t, v, m = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous()
        x = x.view(n * m, v * c, t)
        x = self.data_bn(x)
        x = x.view(n, m, v, c, t)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(n * m, c, t, v)
        return x, n, m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v, m = x.size()
        if c != IN_CHANNELS:
            raise ValueError(f'expected {IN_CHANNELS} channels [x,y,conf,mask], got {c}')
        # reliability must be read from the RAW input, before data_bn
        if self.reliability_mode == 'normalized':
            r = normalized_reliability_from_input(x, eps=self.eps)  # (N*M, T, V)
        else:
            r = reliability_from_input(x)  # (N*M, T, V)
        x, n, m = self._normalise_input(x)

        shapes: list[tuple[int, ...]] = []
        rel_t: list[int] = []
        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            a_base = self.A * importance  # (K,V,V), same 'current adjacency' as B0
            cur_t = x.size(2)
            r_t = project_reliability(r, cur_t)
            a_dyn = build_dynamic_adjacency(a_base, r_t, eps=self.eps, norm_axis=self.norm_axis)
            shapes.append(tuple(int(s) for s in a_dyn.shape))
            rel_t.append(int(cur_t))
            x = _dynamic_st_gcn_forward(gcn, x, a_dyn)
        self.last_adjacency_shapes = shapes
        self.last_reliability_t = rel_t

        if self.variant == 'C2':
            r_final = project_reliability(r, x.size(2))  # (N*M, T_final, V)
            pooled = reliable_global_pool(x, r_final, eps=self.eps)  # (N*M, C)
            pooled = pooled.view(n, m, -1).mean(dim=1)  # (N, C), official M reduction
            x = pooled.view(n, -1, 1, 1)
        else:
            x = F.avg_pool2d(x, x.size()[2:])
            x = x.view(n, m, -1, 1, 1).mean(dim=1)

        x = self.fcn(x)
        x = x.view(x.size(0), -1)
        return x

    def extract_feature(self, x):
        raise NotImplementedError(
            'extract_feature is only defined for the static official B0 model; '
            'use forward() for C1/C2 classification.'
        )


def build_model(
    variant: str,
    in_channels: int = IN_CHANNELS,
    num_class: int = NUM_CLASSES,
    graph_args: dict | None = None,
    edge_importance_weighting: bool = True,
    norm_axis: str = DEFAULT_NORM_AXIS,
    eps: float = DEFAULT_EPS,
    reliability_mode: str = 'raw',
    **kwargs,
):
    """Factory: B0 returns the official Model unchanged; C1/C2 the variant."""
    variant = str(variant).upper()
    if graph_args is None:
        graph_args = dict(GRAPH_ARGS)
    if variant == 'B0':
        if norm_axis != DEFAULT_NORM_AXIS or eps != DEFAULT_EPS:
            raise ValueError('norm_axis/eps only apply to C1/C2; B0 is the official Model')
        if reliability_mode != 'raw':
            raise ValueError('reliability_mode="normalized" is only for C1/C2; B0 has no reliability gate')
        return Model(in_channels, num_class, graph_args, edge_importance_weighting, **kwargs)
    if variant in ('C1', 'C2'):
        return ConfidenceAwareSTGCN(
            variant=variant,
            in_channels=in_channels,
            num_class=num_class,
            graph_args=graph_args,
            edge_importance_weighting=edge_importance_weighting,
            norm_axis=norm_axis,
            eps=eps,
            reliability_mode=reliability_mode,
            **kwargs,
        )
    raise ValueError(f'unknown variant {variant!r}; expected one of {VARIANTS}')


def count_parameters(model: nn.Module) -> dict:
    """Return exact total/trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': int(total), 'trainable': int(trainable)}


def model_config(
    variant: str,
    norm_axis: str = DEFAULT_NORM_AXIS,
    eps: float = DEFAULT_EPS,
    reliability_mode: str = 'raw',
    dropout: float | None = None,
) -> dict:
    """Model hyper-parameters recorded in run_config.json / checkpoints."""
    variant = str(variant).upper()
    if reliability_mode not in RELIABILITY_MODES:
        raise ValueError(f'reliability_mode must be one of {RELIABILITY_MODES}, got {reliability_mode!r}')
    if reliability_mode != 'raw' and variant == 'B0':
        raise ValueError('reliability_mode="normalized" is only for C1/C2; B0 has no reliability gate')
    cfg = {
        'variant': variant,
        'in_channels': IN_CHANNELS,
        'num_class': NUM_CLASSES,
        'graph_args': dict(GRAPH_ARGS),
        'edge_importance_weighting': True,
        'norm_axis': norm_axis if variant in ('C1', 'C2') else None,
        'eps': eps if variant in ('C1', 'C2') else None,
        'T': T_FRAMES, 'V': NUM_NODES, 'M': M_INSTANCES,
        'channels': ['x_std', 'y_std', 'confidence', 'valid_mask'],
    }
    # Tuning-only keys are added only when explicitly requested, so the
    # pre-tuning / formal B0-C2 model_config payload stays exactly as before.
    if reliability_mode != 'raw' or dropout is not None:
        cfg['reliability_mode'] = str(reliability_mode)
        cfg['dropout'] = float(0.0 if dropout is None else dropout)
    if reliability_mode != 'raw':
        cfg['reliability_normalization'] = {
            'm': 'valid_mask',
            'r': 'm*confidence',
            'mu': 'mean of r over valid entries of each window (sum(r)/sum(m))',
            'q': 'clip(r/(mu+eps), 0, 2.5)',
            'rtilde': 'm*(0.2+0.8*q)',
            'replaces': 'r in the C1/C2 dynamic adjacency and the C2 reliable pooling',
            'learnable_gate': False,
        }
    return cfg


__all__ = [
    'NUM_CLASSES', 'IN_CHANNELS', 'NUM_NODES', 'T_FRAMES', 'M_INSTANCES', 'GRAPH_ARGS',
    'VARIANTS', 'DEFAULT_EPS', 'DEFAULT_NORM_AXIS', 'Model', 'ConfidenceAwareSTGCN',
    'RELIABILITY_MODES', 'normalized_reliability_from_input',
    'build_model', 'build_dynamic_adjacency', 'project_reliability', 'reliability_from_input',
    'reliable_global_pool', 'count_parameters', 'model_config',
]
