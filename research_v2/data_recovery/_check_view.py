import json, numpy as np
from pathlib import Path
R=Path(r'D:\kuangshan')
tk={}
for l in open(R/'stgcn_work/track_inventory_v2.jsonl',encoding='utf-8'):
    t=json.loads(l); tk[t['track_id']]=t
s_zero=0; s=0; pad1=0; pad1_zero=0; pad1_low=0; newc={}
for t in tk.values():
    fr=t['frames']; lb=t['labels']; vr=t['valid_ratio']; L=len(fr)
    for st in range(max(0,L-7)):
        f=fr[st:st+8]; l=lb[st:st+8]
        if all(f[i+1]-f[i]==1 for i in range(7)) and len(set(l))==1:
            s+=1
            if np.mean(vr[st:st+8])<=0: s_zero+=1
    if L<8: continue
    fmap={f:i for i,f in enumerate(fr)}
    for a in range(fr[0],fr[-1]-6):
        obs=[fmap.get(x) for x in range(a,a+8)]
        nm=sum(o is None for o in obs)
        if nm!=1: continue
        labs=[lb[o] for o in obs if o is not None]
        if len(set(labs))!=1: continue
        pad1+=1
        vv=np.mean([vr[o] for o in obs if o is not None])
        if vv<=0: pad1_zero+=1
        if vv<0.5: pad1_low+=1
print('S',s,'S_zero',s_zero,'P1',pad1,'P1_zero',pad1_zero,'P1_low',pad1_low)
cf=json.load(open(R/'stgcn_work/tuning_v3/cv_folds.json',encoding='utf-8'))
print(type(cf['clip_to_fold']), list(cf['clip_to_fold'].items())[:3])
print('foldset', sorted(set(cf['clip_to_fold'].values())))
new=['p113','p167','p220','p67','p83','p9']
for c in new:
    ws=[t for t in tk.values() if t['clip_id']==c]
    print(c, 'tracks',len(ws),'len', [len(t['frames']) for t in ws], 'labels', [t['labels'][0] for t in ws])
print('new fold check', [c for c in new if c in cf['clip_to_fold']])
print([k for k in cf if 'new' in k.lower()])
print(json.dumps(cf.get('dataset',{}),ensure_ascii=False)[:800])