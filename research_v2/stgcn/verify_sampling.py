#!/usr/bin/env python
"""CPU-only unit checks for the v2-stgcn oversampling sampler (no training)."""
import sys, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_oversample as tov

FOLDS = Path(r'D:/kuangshan/stgcn_work/tuning_v3/folds')

def main():
    out = {}
    for fold in range(3):
        import pickle
        with open(FOLDS / f'fold{fold}' / 'train_label.pkl', 'rb') as f:
            names, labels = pickle.load(f)
        y = np.asarray(labels, dtype=np.int64)
        meta = json.loads((FOLDS / f'fold{fold}' / 'dataset_meta.json').read_text(encoding='utf-8'))
        class_names = meta['class_names']
        N = len(y)
        for alpha in (0.5, 0.75, 1.0):
            st = tov.sampling_statistics(y, class_names, alpha)
            n = st['n']
            assert np.allclose(st['raw_weight'], n.astype(float) ** (-alpha))
            assert np.isclose(st['expected_draws'].sum(), N, atol=1e-9)
            assert np.allclose(st['effective_multiplier'], st['expected_draws'] / n)
            if alpha == 1.0:
                assert np.allclose(st['expected_draws'], N / len(n), atol=1e-9)
                assert np.allclose(st['class_probability'], 1.0 / len(n), atol=1e-12)
            # determinism across two samplers with same seed (3 epochs each)
            def draw(seed):
                g = torch.Generator(); g.manual_seed(seed)
                s = tov.RecordingWeightedRandomSampler(torch.as_tensor(st['per_sample_weight'], dtype=torch.float64), N, True, g)
                seqs = []
                for _ in range(3):
                    seqs.append(np.array(list(s)))
                return seqs
            a = draw(42 + tov.SAMPLER_SEED_OFFSET)
            b = draw(42 + tov.SAMPLER_SEED_OFFSET)
            c = draw(43 + tov.SAMPLER_SEED_OFFSET)
            assert all(np.array_equal(x, y_) for x, y_ in zip(a, b)), 'same seed must reproduce'
            assert not np.array_equal(a[0], c[0]), 'different seed should differ'
            assert not np.array_equal(a[0], a[1]), 'epochs should resample'
            # DataLoader smoke: 2 epochs over TensorDataset -> 2*N samples, recording works
            x = torch.zeros(N, 1)
            ds = TensorDataset(x, torch.from_numpy(y))
            g = torch.Generator(); g.manual_seed(42 + tov.SAMPLER_SEED_OFFSET)
            s = tov.RecordingWeightedRandomSampler(torch.as_tensor(st['per_sample_weight'], dtype=torch.float64), N, True, g)
            dl = DataLoader(ds, batch_size=32, shuffle=False, sampler=s, num_workers=0, drop_last=False)
            epochs_seen = []
            for ep in range(2):
                cnt = 0
                for xb, yb in dl:
                    cnt += len(yb)
                assert cnt == N, f'epoch got {cnt} != {N}'
                assert s.last_indices is not None and len(s.last_indices) == N
                epochs_seen.append(np.bincount(y[s.last_indices], minlength=len(n)).tolist())
            # 30-epoch realized mean close to expectation
            g = torch.Generator(); g.manual_seed(42 + tov.SAMPLER_SEED_OFFSET)
            s = tov.RecordingWeightedRandomSampler(torch.as_tensor(st['per_sample_weight'], dtype=torch.float64), N, True, g)
            dl = DataLoader(ds, batch_size=32, shuffle=False, sampler=s, num_workers=0, drop_last=False)
            draws = []
            for ep in range(30):
                for _ in dl:
                    pass
                draws.append(np.bincount(y[s.last_indices], minlength=len(n)))
            draws = np.array(draws)
            mean_draw = draws.mean(axis=0)
            out[f'fold{fold}_alpha{alpha}'] = {
                'train_counts': n.tolist(),
                'expected_draws': st['expected_draws'].round(2).tolist(),
                'effective_multiplier': st['effective_multiplier'].round(3).tolist(),
                'realized_mean_30ep': mean_draw.round(1).tolist(),
                'max_abs_rel_err_mean_vs_expected': float(np.max(np.abs(mean_draw - st['expected_draws']) / np.maximum(st['expected_draws'], 1))),
                'epoch0_draws_fold0': draws[0].tolist() if fold == 0 else None,
            }
            print(f'fold{fold} alpha={alpha}: counts={n.tolist()} expected={np.round(st["expected_draws"],1).tolist()} '
                  f'realized_mean={np.round(mean_draw,1).tolist()} deterministic=OK', flush=True)
    (HERE / 'sampling_verification.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('ALL SAMPLER CHECKS PASSED')

if __name__ == '__main__':
    main()
