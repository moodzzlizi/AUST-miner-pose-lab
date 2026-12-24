from __future__ import annotations
import gc, json, pathlib, sys, time
import torch
ROOT = pathlib.Path(r'D:\kuangshan\stgcn_work')
sys.path.insert(0, str(ROOT))
import model_variants as mv
CKPT_DIR = ROOT / 'tuning_v3' / 'deliverables'
OUT = ROOT / 'tuning_v3' / 'refit_benchmark.json'
def load_ckpt(seed):
    p = CKPT_DIR / f'stgcn_AUG_all97_seed{seed}_epoch24_last.pth'
    ck = torch.load(p, map_location='cpu', weights_only=False)
    cfg = ck['model_config']
    m = mv.build_model('B0', in_channels=int(cfg['in_channels']), num_class=int(cfg['num_class']), graph_args=cfg['graph_args'], edge_importance_weighting=bool(cfg['edge_importance_weighting']), dropout=float(cfg.get('dropout', 0.0)))
    m.load_state_dict(ck['state_dict'], strict=True)
    assert int(ck['epoch']) == 24
    return m, p, ck
def main():
    assert torch.cuda.is_available()
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    records = []
    for seed in (42, 43, 44):
        torch.cuda.empty_cache(); gc.collect(); torch.cuda.reset_peak_memory_stats(dev)
        m, ckpt_path, ck = load_ckpt(seed)
        m = m.to(dev).eval()
        mparams = sum(p.numel() for p in m.parameters() if p.requires_grad)
        row = {'seed': seed, 'checkpoint': str(ckpt_path), 'epoch': int(ck['epoch']), 'parameters': int(mparams), 'batch': {}}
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
            row['batch'][str(bs)] = {'mean_latency_ms_per_batch': ms, 'latency_ms_per_window': ms/bs, 'windows_per_second': 1000.0*bs/ms, 'warmup_calls': warm, 'timed_calls': reps, 'gpu_peak_allocated_mib': torch.cuda.max_memory_allocated(dev)/(1024**2)}
            del x
        records.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del m; torch.cuda.empty_cache(); gc.collect()
    payload = {'input_shape': [1,4,8,14,1], 'device': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'measure': 'torch.cuda.Event timing around forward-only calls, inference_mode, warmup excluded; cudnn.benchmark=True', 'scope': 'ST-GCN classifier only; excludes detection, RTMPose, tracking, window assembly, decoding, UI', 'checkpoints': 'final last-epoch (epoch 24) full-97-clip refits, not best_model', 'records': records}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print('WROTE', OUT, flush=True)
    return 0
if __name__ == '__main__': raise SystemExit(main())
