from __future__ import annotations
import os, shutil, time, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PARENT=ROOT/'portable_build'
STAGE=PARENT/'MinerPoseLab_Portable_v2.0.0'
SKIP={'__pycache__','.git'}

def copy_tree(src: Path, dst: Path, skip_pyc=True):
    t=time.time(); n=0; b=0
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:]=[d for d in dirnames if d not in SKIP]
        rel=Path(dirpath).relative_to(src)
        (dst/rel).mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            if skip_pyc and fn.endswith('.pyc'): continue
            sp=Path(dirpath)/fn; dp=dst/rel/fn
            shutil.copy2(sp,dp); n+=1; b+=sp.stat().st_size
    print(f'copied {src} -> {dst}: {n} files, {b/1048576:.0f}MB, {time.time()-t:.1f}s', flush=True)

def copy_single(rel: str):
    s=ROOT/rel; d=STAGE/rel
    if not s.is_file(): raise FileNotFoundError(s)
    d.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(s,d)

tr=Path(__file__).resolve().parent

def main():
    if STAGE.exists(): shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    # Python/CUDA runtime: exact copy of the working local env first
    copy_tree(Path(r'D:/anaconda3.5/envs/stgcn'), STAGE/'runtime'/'python', skip_pyc=False)

    # Proven minimal application assets from the existing offline-bundle selection
    for rel in ['miner_system/.vendor','miner_system/miner_demo','miner_system/scripts','third_party/st-gcn','third_party/mmpose-main','stgcn_work/tuning_v3/folds','demo_samples','research_v2/final','mlp_work/deliverables']:
        copy_tree(ROOT/rel, STAGE/rel)
    for rel in ['miner_system/README.md','miner_system/DEMO_REPORT.md','miner_system/OFFLINE_README.md','miner_system/requirements-demo.txt','miner_system/start_demo.ps1','miner_system/start_demo.cmd','miner_system/.torch_home/hub/checkpoints/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth','stgcn_work/model_variants.py','stgcn_work/tuning_v3/model_tuning.py','stgcn_work/tuning_v3/augment_tuning.py','mlp_work/model_mlp.py','rtmpose-m_simcc-crowdpose_pt-aic-coco_210e-256x192-e6192cac_20230224.pth','DEVELOPMENT_WORKFLOW.md','OFFLINE_README.md','README.md','docs/REPRODUCTION_GUIDE.md','docs/PORTABLE_V2.0.0_VERIFICATION.md']:
        copy_single(rel)

    # Make the one editable-install hook relative to this copied environment
    site=STAGE/'runtime/python/Lib/site-packages'
    pths=list(site.glob('*.pth')); print('pth:',pths)
    hit=[]
    for p in pths:
        txt=p.read_text(encoding='utf-8',errors='ignore')
        if 'torchlight' in txt.lower() or 'kuangshan' in txt.lower():
            if 'D:' not in txt and 'kuangshan' not in txt.lower(): continue
            relpath=os.path.relpath(STAGE/'third_party/st-gcn/torchlight', site)
            p.write_text(relpath+'\n',encoding='utf-8')
            hit.append((str(p),relpath))
    if not hit: raise RuntimeError('no editable torchlight .pth patched')
    print('patched',hit)
    for rel in ['miner_system/portable_build/PORTABLE_README.md','miner_system/portable_build/使用说明.txt']:
        shutil.copy2(tr/Path(rel).name, STAGE/Path(rel).name)
    for d in [STAGE/'miner_system/runtime/jobs/_uploads', STAGE/'miner_system/runtime/jobs']:
        d.mkdir(parents=True,exist_ok=True)
    print('STAGE_OK',STAGE)
if __name__=='__main__': main()