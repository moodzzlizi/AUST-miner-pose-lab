
import json, time, sys
from pathlib import Path
import torch
sys.path.insert(0, r'D:\kuangshan\mlp_work')
from model_mlp import load_checkpoint, model_from_checkpoint, count_parameters
ROOT=Path(r'D:\kuangshan\mlp_work\runs\formal_v1')
OUT=Path(r'D:\kuangshan\mlp_work\runs\formal_v1\mlp_inference_benchmark.json')
cases=[('M0',43),('M1',42)]
out={'scope':'MLP forward only (56-dim skeleton features -> 8-class probabilities); excludes detector, RTMPose, feature construction, tracking, API','device':torch.cuda.get_device_name(0),'torch':torch.__version__,'cases':[]}
torch.set_num_threads(4)
for v,s in cases:
    cp=ROOT/f'{v}_seed{s}'/'best_model.pth'
    payload=load_checkpoint(cp); model=model_from_checkpoint(payload).cuda().eval()
    rec={'variant':v,'seed':s,'checkpoint':str(cp),'params':count_parameters(model),'epoch':int(payload.get('epoch'))}
    for bs in [1,256,1024]:
        x=torch.randn(bs,56,device='cuda')
        with torch.inference_mode():
            for _ in range(50): model(x)
            torch.cuda.synchronize()
            reps=300 if bs==1 else 200
            st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
            st.record()
            for _ in range(reps): model(x)
            en.record(); torch.cuda.synchronize()
            ms=st.elapsed_time(en)/reps
        rec[f'bs{bs}']={'avg_ms':ms,'per_sample_ms':ms/bs,'samples_per_s':bs*1000/ms}
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(): model(torch.randn(1024,56,device='cuda'))
    torch.cuda.synchronize()
    rec['peak_allocated_mb_for_bs1024']=torch.cuda.max_memory_allocated()/2**20
    out['cases'].append(rec)
OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
