#!/usr/bin/env python
"""No-training smoke checks for the ST-GCN CrowdPose14 graph and B0 model.

Scope: read-only math and instantiation checks. No training data is read,
no training is started, and no files are written (stdout only).

Run:
    D:/anaconda3.5/envs/stgcn/python.exe D:/kuangshan/stgcn_work/agent_graph_smoke.py

Sections:
  1. Graph(layout='crowdpose14', strategy='uniform'): topology, adjacency math,
     connectivity, deterministic reference normalization.
  2. Regression: existing openpose / ntu-rgb+d / ntu_edge layouts still work.
  3. Config: config/st_gcn/dslmf/b0_crowdpose14_t8_train.yaml is official-style
     and sets in_channels=4, num_class=8, graph layout=crowdpose14.
  4. Official net.st_gcn.Model B0 instantiation + synthetic T=8 forward /
     backward / extract_feature, CPU only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT / 'third_party' / 'st-gcn'
CONFIG_PATH = REPO / 'config' / 'st_gcn' / 'dslmf' / 'b0_crowdpose14_t8_train.yaml'
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

NUM_NODE = 14
CENTER = 13
EXPECTED_NEIGHBORS = [
    (13, 12), (13, 0), (0, 2), (2, 4), (13, 1), (1, 3), (3, 5),
    (0, 6), (6, 7), (7, 1), (6, 8), (8, 10), (7, 9), (9, 11),
]
EXPECTED_SELF = [(i, i) for i in range(NUM_NODE)]
RESULTS = []


def record(name, ok, detail=None):
    RESULTS.append({'name': name, 'ok': bool(ok), 'detail': detail})
    suffix = '' if detail is None else '  ' + json.dumps(detail, ensure_ascii=False, default=str)
    print(('PASS ' if ok else 'FAIL ') + name + suffix, flush=True)


def require(cond, name, detail=None):
    record(name, cond, detail)
    if not cond:
        raise AssertionError(name)


def check_graph():
    from net.utils.graph import Graph

    g = Graph(layout='crowdpose14', strategy='uniform')
    require(g.num_node == NUM_NODE, 'graph c14: num_node == 14')
    require(g.center == CENTER, 'graph c14: center == 13 (neck)')
    require(len(g.edge) == 28, 'graph c14: edge count == 14 self + 14 neighbor', {'len': len(g.edge)})
    require(g.edge[:NUM_NODE] == EXPECTED_SELF, 'graph c14: 14 self links [(i,i) for i in 0..13]')
    require(g.edge[NUM_NODE:] == EXPECTED_NEIGHBORS,
            'graph c14: neighbor edges exactly match the required 14-edge list')

    # Expected support from the required edge list (undirected, plus self links).
    support = np.eye(NUM_NODE, dtype=bool)
    for i, j in EXPECTED_NEIGHBORS:
        support[i, j] = True
        support[j, i] = True
    n_dir = int(support.sum())
    require(n_dir == 42, 'graph c14: support has 14 self + 28 directed neighbor entries', {'n': n_dir})

    A = g.A
    require(isinstance(A, np.ndarray) and A.shape == (1, NUM_NODE, NUM_NODE),
            'graph c14: A shape == (1, 14, 14)', {'shape': list(A.shape)})
    require(bool(np.isfinite(A).all()), 'graph c14: A all finite')
    require(bool((A >= 0).all()), 'graph c14: A non-negative')
    require(np.array_equal(A[0] > 0, support), 'graph c14: A support == self links + required neighbor edges')
    require(np.array_equal(A[0] > 0, A[0].T > 0), 'graph c14: A support is symmetric')

    # Deterministic reference for official uniform adjacency:
    # normalize_digraph(B): AD = B @ diag(1 / colsum(B)).
    B = support.astype(np.float64)
    ref = B / B.sum(axis=0, keepdims=True)
    require(bool(np.allclose(A[0], ref, rtol=0.0, atol=1e-12)),
            'graph c14: A equals independent reference normalize_digraph(B)')
    require(bool(np.allclose(A[0].sum(axis=0), 1.0, atol=1e-12)),
            'graph c14: column sums == 1 (uniform column-stochastic)')
    require(bool(np.allclose(np.diag(A[0]), 1.0 / B.sum(axis=0), atol=1e-12)),
            'graph c14: diagonal == 1/(degree+1)')
    require(bool(np.allclose(A[0][~support], 0.0)), 'graph c14: entries outside support are 0')

    hop = g.hop_dis
    require(hop.shape == (NUM_NODE, NUM_NODE), 'graph c14: hop_dis shape (14,14)')
    require(np.array_equal(hop == 0, np.eye(NUM_NODE, dtype=bool)), 'graph c14: hop_dis==0 is exactly the diagonal')
    require(np.array_equal(hop == 1, support & ~np.eye(NUM_NODE, dtype=bool)),
            'graph c14: hop_dis==1 is exactly the 14 undirected neighbor edges')
    require(int(np.isinf(hop).sum()) == NUM_NODE * NUM_NODE - n_dir,
            'graph c14: hop_dis inf only for pairs farther than max_hop=1')

    # Connectivity: BFS over the neighbor edges only (self links ignored).
    nbrs = {i: set() for i in range(NUM_NODE)}
    for i, j in EXPECTED_NEIGHBORS:
        nbrs[i].add(j)
        nbrs[j].add(i)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in nbrs[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    require(len(seen) == NUM_NODE, 'graph c14: all 14 nodes reachable from node 0', {'reached': len(seen)})
    require(all(nbrs[i] for i in range(NUM_NODE)), 'graph c14: no isolated node')
    deg = {str(i): len(nbrs[i]) for i in range(NUM_NODE)}
    print('INFO graph c14 degrees: ' + json.dumps(deg))

    # Other partition strategies should still work for the new topology.
    for strategy, k in [('distance', 2), ('spatial', 3)]:
        gx = Graph(layout='crowdpose14', strategy=strategy)
        require(gx.A.shape == (k, NUM_NODE, NUM_NODE) and bool(np.isfinite(gx.A).all()),
                'graph c14: strategy %s builds finite A (%d,14,14)' % (strategy, k), {'shape': list(gx.A.shape)})

    try:
        Graph(layout='no-such-layout')
        ok_bad = False
    except ValueError:
        ok_bad = True
    require(ok_bad, 'graph: unknown layout still raises ValueError')


def check_original_layouts():
    from net.utils.graph import Graph

    expected = {'openpose': (18, 1), 'ntu-rgb+d': (25, 20), 'ntu_edge': (24, 2)}
    for layout, (n, center) in expected.items():
        g = Graph(layout=layout, strategy='uniform')
        require(g.num_node == n and g.center == center,
                'regression: %s topology unchanged (num_node=%d, center=%d)' % (layout, n, center))
        require(g.A.shape == (1, n, n) and bool(np.isfinite(g.A).all()),
                'regression: %s uniform A finite, shape (1,%d,%d)' % (layout, n, n), {'shape': list(g.A.shape)})
        require(bool(np.allclose(g.A[0].sum(axis=0), 1.0, atol=1e-12)),
                'regression: %s uniform A column-stochastic' % layout)
        require(int(g.A[0].sum()) == n, 'regression: %s uniform A total mass preserved' % layout)
        gs = Graph(layout=layout, strategy='spatial')
        gd = Graph(layout=layout, strategy='distance')
        require(gs.A.shape == (3, n, n) and gd.A.shape == (2, n, n),
                'regression: %s spatial/distance branches unchanged' % layout)


def check_config():
    import yaml

    require(CONFIG_PATH.is_file(), 'config file exists: ' + str(CONFIG_PATH))
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding='utf-8'))
    require(isinstance(cfg, dict), 'config parses to a mapping')

    required_top = ['work_dir', 'feeder', 'train_feeder_args', 'test_feeder_args',
                    'model', 'model_args', 'weight_decay', 'base_lr', 'step',
                    'device', 'batch_size', 'test_batch_size', 'num_epoch']
    missing = [k for k in required_top if k not in cfg]
    require(not missing, 'config: official-style required keys present', {'missing': missing})
    require(cfg.get('feeder') == 'feeder.feeder.Feeder', 'config: feeder == feeder.feeder.Feeder')
    require(cfg.get('model') == 'net.st_gcn.Model', 'config: model == net.st_gcn.Model')

    ma = cfg.get('model_args') or {}
    require(ma.get('in_channels') == 4, 'config: model_args.in_channels == 4')
    require(ma.get('num_class') == 8, 'config: model_args.num_class == 8')
    require(ma.get('edge_importance_weighting') is True, 'config: edge_importance_weighting is True')
    require(ma.get('dropout') == 0.5, 'config: dropout == 0.5')
    ga = ma.get('graph_args') or {}
    require(ga.get('layout') == 'crowdpose14' and ga.get('strategy') == 'uniform',
            'config: graph_args layout=crowdpose14, strategy=uniform')

    # T=8 compatibility: never crop/pad/move the 8-frame windows.
    tfa = cfg.get('train_feeder_args') or {}
    bad = [k for k in ('window_size', 'random_choose', 'random_move') if k in tfa]
    require(not bad, 'config: no temporal window_size/random_choose/random_move overrides (keeps T=8)',
            {'present': bad})
    for section in ('train_feeder_args', 'test_feeder_args'):
        args = cfg.get(section) or {}
        require(bool(args.get('data_path')) and bool(args.get('label_path')),
                'config: %s has data_path and label_path' % section)
        for key in ('data_path', 'label_path'):
            rel = str(args.get(key, ''))
            require('data/stgcn_dslmf_v2/' in rel.replace('\\', '/'),
                    'config: %s.%s points into data/stgcn_dslmf_v2' % (section, key), {'value': rel})

    data_files = [REPO / cfg['train_feeder_args']['data_path'],
                  REPO / cfg['train_feeder_args']['label_path'],
                  REPO / cfg['test_feeder_args']['data_path'],
                  REPO / cfg['test_feeder_args']['label_path']]
    present = {p.name: p.is_file() for p in data_files}
    print('INFO dataset v2 files currently present (not required for this graph/model smoke): '
          + json.dumps(present))
    return cfg


def check_b0_model(cfg):
    import torch
    from net.st_gcn import Model
    from net.utils.graph import Graph

    print('INFO python=%s numpy=%s torch=%s cuda_available=%s' % (
          sys.version.split()[0], np.__version__, torch.__version__, torch.cuda.is_available()))
    torch.manual_seed(0)
    np.random.seed(0)
    ma = cfg['model_args']
    # Official main.py does: import_class(arg.model)(**arg.model_args)
    model = Model(**ma)
    model.eval()

    total = int(sum(p.numel() for p in model.parameters()))
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    record('B0: official Model(**model_args) instantiated', True,
           {'total_params': total, 'trainable_params': trainable})

    require(model.graph.num_node == NUM_NODE and model.graph.center == CENTER,
            'B0: model.graph is crowdpose14 (num_node=14, center=13)')
    require(tuple(model.A.shape) == (1, NUM_NODE, NUM_NODE), 'B0: A buffer shape (1,14,14)',
            {'shape': list(model.A.shape)})
    require(bool(torch.isfinite(model.A).all()), 'B0: A buffer all finite')
    g = Graph(layout='crowdpose14', strategy='uniform')
    require(bool(np.allclose(model.A.detach().cpu().numpy(), g.A, atol=1e-12)),
            'B0: model.A buffer equals Graph(crowdpose14).A')
    require(len(model.st_gcn_networks) == 10, 'B0: 10 official st_gcn blocks')
    require(isinstance(model.edge_importance, torch.nn.ParameterList) and len(model.edge_importance) == 10,
            'B0: 10 edge_importance parameters')
    require(all(tuple(e.shape) == (1, NUM_NODE, NUM_NODE) for e in model.edge_importance),
            'B0: every edge_importance has shape (1,14,14)')
    require(model.data_bn.num_features == ma['in_channels'] * NUM_NODE,
            'B0: data_bn num_features == 4*14 == 56', {'num_features': model.data_bn.num_features})
    require(model.fcn.in_channels == 256 and model.fcn.out_channels == ma['num_class'],
            'B0: fcn maps 256 -> num_class=8')

    # --- eval-mode forward: synthetic (N, C, T=8, V=14, M=1) ---
    torch.manual_seed(1)
    x = torch.randn(2, 4, 8, 14, 1)
    with torch.no_grad():
        y = model(x)
    require(tuple(y.shape) == (2, 8), 'B0: eval forward (2,4,8,14,1) -> (2,8)', {'shape': list(y.shape)})
    require(bool(torch.isfinite(y).all()), 'B0: eval output all finite', {'y_abs_max': float(y.abs().max())})
    with torch.no_grad():
        y1 = model(torch.randn(1, 4, 8, 14, 1))
    require(tuple(y1.shape) == (1, 8) and bool(torch.isfinite(y1).all()),
            'B0: eval forward batch N=1 -> (1,8), finite')

    # --- extract_feature on the same T=8 input ---
    with torch.no_grad():
        out, feat = model.extract_feature(torch.randn(2, 4, 8, 14, 1))
    require(tuple(out.shape) == (2, 8, 2, 14, 1), 'B0: extract_feature output shape (2,8,2,14,1)',
            {'shape': list(out.shape)})
    require(tuple(feat.shape) == (2, 256, 2, 14, 1), 'B0: extract_feature feature shape (2,256,2,14,1)',
            {'shape': list(feat.shape)})

    # --- train-mode synthetic forward + backward (no optimizer step, no data) ---
    model.train()
    torch.manual_seed(2)
    x = torch.randn(4, 4, 8, 14, 1)
    y = model(x)
    require(tuple(y.shape) == (4, 8) and bool(torch.isfinite(y).all()),
            'B0: train-mode forward (4,4,8,14,1) -> (4,8), finite')
    loss = torch.nn.functional.cross_entropy(y, torch.tensor([0, 1, 2, 3]))
    require(bool(torch.isfinite(loss)), 'B0: synthetic CE loss finite', {'loss': float(loss.detach())})
    loss.backward()
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    no_grad = [n for n, p in params if p.grad is None]
    require(not no_grad, 'B0: all trainable params received a gradient', {'no_grad_count': len(no_grad)})
    bad_grad = [n for n, p in params if not bool(torch.isfinite(p.grad).all())]
    require(not bad_grad, 'B0: all parameter gradients finite')
    gnorm = float(torch.sqrt(sum(p.grad.detach().pow(2).sum() for _, p in params)))
    require(gnorm > 0.0, 'B0: global gradient norm > 0', {'grad_norm': gnorm})
    record('B0: synthetic backward completed (no optimizer step, no training)', True,
           {'n_param_tensors': len(params), 'grad_norm': round(gnorm, 6)})


def main():
    ap = argparse.ArgumentParser(description='ST-GCN CrowdPose14 graph/B0 no-training smoke')
    ap.add_argument('--skip-model', action='store_true', help='run pure Graph/config checks only')
    ap.add_argument('--json', action='store_true', help='also print the full check list as JSON')
    args = ap.parse_args()
    t0 = time.time()
    summary = {'ok': False}
    try:
        check_graph()
        check_original_layouts()
        cfg = check_config()
        if not args.skip_model:
            check_b0_model(cfg)
        summary = {'ok': True, 'n_checks': len(RESULTS), 'elapsed_sec': round(time.time() - t0, 3)}
    except Exception as exc:  # noqa: BLE001
        print('ERROR: %s: %s' % (type(exc).__name__, exc))
        traceback.print_exc()
        summary = {'ok': False, 'error': '%s: %s' % (type(exc).__name__, exc),
                   'n_checks': len(RESULTS), 'elapsed_sec': round(time.time() - t0, 3)}
    print('SMOKE_RESULT ' + json.dumps(summary, ensure_ascii=False))
    if args.json:
        print(json.dumps({'summary': summary, 'checks': RESULTS}, ensure_ascii=False, indent=2))
    return 0 if summary['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
