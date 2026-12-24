from __future__ import annotations
import json, pathlib, sys, time, gc
import torch
ROOT = pathlib.Path(r'D:\kuangshan\stgcn_work')
sys.path.insert(0, str(ROOT))
import model_variants as mv
RUNS = ROOT / 'runs' / 'formal_v2'
OUT = ROOT / 'inference_benchmark.json'

def load_model(variant, seed):
    ckpt_path = RUNS / f'{variant}_seed{seed}' / 'best_model.pth'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt.get('model_config') or {}
    m = mv.build_model(variant, in_channels=int(cfg.get('in_channels', mv.IN_CHANNELS)),
        num_class=int(cfg.get('num_class', mv.NUM_CLASSES)),
        graph_args=cfg.get('graph_args') or dict(mv.GRAPH_ARGS),
        edge_importance_weighting=bool(cfg.get('edge_importance_weighting', True)),
        norm_axis=cfg.get('norm_axis') or mv.DEFAULT_NORM_AXIS,
        eps=float(cfg.get('eps') if cfg.get('eps') is not None else mv.DEFAULT_EPS))
    m.load_state_dict(ckpt['state_dict'], strict=True)
    return m, ckpt_path

def main():
    dev = torch.device('cuda')
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark = True
    records = []
    for variant in ('B0','C1','C2'):
        for seed in (42,43,44):
            torch.cuda.empty_cache(); gc.collect()
            torch.cuda.reset_peak_memory_stats(dev)
            m, ckpt_path = load_model(variant, seed)
            weights_peak = torch.cuda.max_memory_allocated(dev)
            m = m.to(dev).eval()
            row = {'variant': variant, 'seed': seed, 'checkpoint': str(ckpt_path), 'batch': {}}
            for bs, warm, reps in ((1, 50, 200), (32, 20, 100)):
                x = torch.randn(bs, 4, 8, 14, 1, device=dev)
                with torch.inference_mode():
                    for _ in range(warm): m(x)
                torch.cuda.synchronize()
                st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
                st.record()
                with torch.inference_mode():
                    for _ in range(reps): m(x)
                en.record(); torch.cuda.synchronize()
                ms = st.elapsed_time(en) / reps
                row['batch'][str(bs)] = {'mean_latency_ms_per_batch': ms,
                    'latency_ms_per_window': ms / bs, 'windows_per_second': 1000.0 * bs / ms,
                    'warmup_calls': warm, 'timed_calls': reps, 'gpu_peak_allocated_mib': torch.cuda.max_memory_allocated(dev)/(1024**2)}
            row['weights_peak_allocated_mib'] = weights_peak/(1024**2)
            del m, ckpt_path
            torch.cuda.empty_cache(); gc.collect()
            print(json.dumps({k:row[k] for k in ('variant','seed','batch')}, ensure_ascii=False), flush=True)
            records.append(row)
    payload = {'input_shape': [1,4,8,14,1], 'device': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'measure': 'torch.cuda.Event timing around and-only forward calls, no-grad; warmup excluded; cudnn.benchmark=True',
        'scope': 'ST-GCN classifier only; excludes person detection, RTMPose, tracking, preprocessing, tracking window assembly, and UI',
        'records': records}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print('WROTE', OUT, flush=True)
    return 0
if __name__ == '__main__': raise SystemExit(main())
