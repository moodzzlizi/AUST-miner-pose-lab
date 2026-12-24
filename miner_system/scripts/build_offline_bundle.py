#!/usr/bin/env python
"""Assemble the self-contained offline demo download (without the Python runtime)."""
from __future__ import annotations
import argparse, hashlib, json, os, time, zipfile
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_OUT = WORKSPACE / 'miner_system/miner_demo/frontend/downloads/miner_demo_offline_20261225.zip'
SKIP_PARTS = {'__pycache__', '.git'}

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def collect():
    files = []
    def add_tree(rel, exclude=None):
        root = WORKSPACE / rel
        if not root.is_dir(): raise FileNotFoundError(root)
        for p in sorted(root.rglob('*')):
            if not p.is_file(): continue
            if any(part in SKIP_PARTS for part in p.parts): continue
            arc = p.relative_to(WORKSPACE).as_posix()
            if p.suffix.lower() == '.pyc': continue
            if exclude and exclude(arc): continue
            files.append((p, arc))
    add_tree('miner_system/.vendor')
    add_tree('miner_system/miner_demo', exclude=lambda a: a.startswith('miner_system/miner_demo/frontend/downloads/'))
    add_tree('miner_system/scripts')
    add_tree('third_party/st-gcn')
    add_tree('third_party/mmpose-main')
    add_tree('stgcn_work/tuning_v3/folds')
    add_tree('demo_samples')
    add_tree('research_v2/final')
    add_tree('mlp_work/deliverables')
    singles = [
        'miner_system/README.md', 'miner_system/DEMO_REPORT.md', 'miner_system/OFFLINE_README.md',
        'miner_system/requirements-demo.txt', 'miner_system/start_demo.ps1', 'miner_system/start_demo.cmd',
        'miner_system/.torch_home/hub/checkpoints/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth',
        'stgcn_work/model_variants.py', 'stgcn_work/tuning_v3/model_tuning.py', 'stgcn_work/tuning_v3/augment_tuning.py',
        'mlp_work/model_mlp.py',
        'rtmpose-m_simcc-crowdpose_pt-aic-coco_210e-256x192-e6192cac_20230224.pth',
        'DEVELOPMENT_WORKFLOW.md', 'OFFLINE_README.md', 'README.md', 'docs/REPRODUCTION_GUIDE.md'
    ]
    for s in singles:
        p = WORKSPACE / s
        if not p.is_file(): raise FileNotFoundError(p)
        files.append((p, s))
    # stable de-dup
    d = {}
    for p, a in files:
        if a in d and d[a] != p: raise RuntimeError('duplicate arcname '+a)
        d[a] = p
    return [(d[a], a) for a in sorted(d)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--level', type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.tmp')
    files = collect()
    entries = []; t0 = time.time()
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=args.level) as zf:
        for i, (p, arc) in enumerate(files, 1):
            raw = p.stat().st_size
            entries.append({'path': arc, 'bytes': raw, 'sha256': sha256_file(p)})
            zf.write(p, arc)
            if i % 400 == 0: print(f'{i}/{len(files)} files, {time.time()-t0:.1f}s', flush=True)
        manifest = {'schema': 'miner-demo-offline-manifest-v1', 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'purpose': '课程设计演示离线包；不含 Python 环境；不是安全告警产品', 'file_count': len(entries),
                    'uncompressed_bytes': sum(e['bytes'] for e in entries), 'files': entries}
        zf.writestr('OFFLINE_MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))
    os.replace(tmp, out)
    sha = sha256_file(out)
    summary = {'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'path': str(out.as_posix()),
               'bytes': out.stat().st_size, 'sha256': sha, 'file_count': len(entries) + 1,
               'uncompressed_bytes': sum(e['bytes'] for e in entries), 'build_seconds': round(time.time()-t0, 2),
               'not_included': ['Python runtime / conda env', 'training datasets/runs', 'runtime QA outputs', 'download itself inside itself'],
               'files': len(files)}
    side = WORKSPACE / 'miner_system/runtime/offline_bundle_summary.json'; side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (WORKSPACE / 'miner_system/runtime/offline_bundle.sha256').write_text(f"{sha}  {out.name}\n", encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__': main()
