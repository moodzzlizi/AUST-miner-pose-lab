
import json, re, collections
from pathlib import Path
import numpy as np
ROOT=Path(r'D:\kuangshan')
tracks=[json.loads(l) for l in (ROOT/'stgcn_work'/'track_inventory_v2.jsonl').open(encoding='utf-8')]
wins=[json.loads(l) for l in (ROOT/'data'/'stgcn_dslmf_v2'/'windows_metadata.jsonl').open(encoding='utf-8')]
tk={t['track_id']:t for t in tracks}
basekeys={(w['track_id'],w['start_index']) for w in wins}
basew={(w['track_id'],w['start_index']):w for w in wins}
# all-start strict
S=set(); GP=[]; MX=[]; MXG=[]
for t in tracks:
    fr=t['frames']; lab=t['labels']; L=len(fr)
    for s in range(0,L-7):
        f=fr[s:s+8]; l=lab[s:s+8]
        con=bool((np.diff(f)==1).all()); homo=len(set(l))==1
        if con and homo: S.add((t['track_id'],s))
        elif homo: GP.append((t['track_id'],s))
        elif con: MX.append((t['track_id'],s))
        else: MXG.append((t['track_id'],s))
print('strict allstart',len(S),'GP',len(GP),'MX',len(MX),'MXG',len(MXG))
# gap distribution by max_gap and n_gaps
def gapinfo(tid,s):
    fr=tk[tid]['frames'][s:s+8]; d=np.diff(fr)
    return int((d>1).sum()), int(d.max()), int(fr[-1]-fr[0])
c=collections.Counter(gapinfo(*k) for k in GP)
print('GP by (ng,mg,span) top:',c.most_common(20))
for lim in [2,3,4,5,7,10]:
    print('  GP maxgap<=',lim, sum(1 for k in GP if gapinfo(*k)[1]<=lim), 'ng<=1', sum(1 for k in GP if gapinfo(*k)[0]<=1))
for comb in [(1,2),(1,3),(2,2),(2,3),(1,5)]:
    print('  ng,mg<=',comb, sum(1 for k in GP if gapinfo(*k)[0]<=comb[0] and gapinfo(*k)[1]<=comb[1]))
# valid ratio of gap windows: min valid per frame
import statistics
vr=[min(tk[k[0]]['valid_ratio'][k[1]:k[1]+8]) for k in GP]
print('GP min per-window valid_ratio percentiles', np.percentile(vr,[0,1,5,25,50]), 'any <0.5:',sum(1 for v in vr if v<0.5))
# padded frame-span policy
padded=[]; padded_homo=[]
for t in tracks:
    fr=t['frames']; lab=t['labels']; L=len(fr)
    if L<8: continue
    fmap={f:(lab[i],i) for i,f in enumerate(fr)}
    for a in range(fr[0], fr[-1]-7+1):
        obs=[fmap.get(x) for x in range(a,a+8)]
        n_obs=sum(o is not None for o in obs)
        if n_obs==0: continue
        labs=[o[0] for o in obs if o is not None]
        padded.append((t['track_id'],a,8-n_obs,len(set(labs))==1))
homo_pad=[p for p in padded if p[3]]
print('padded nonzero obs spans',len(padded),'homogeneous',len(homo_pad))
print('padded hom by n_missing',collections.Counter(p[2] for p in homo_pad).most_common(15))
print('padded hom by n_missing <=2',sum(1 for p in homo_pad if p[2]<=2),'<=1',sum(1 for p in homo_pad if p[2]==1))
print('padded hom clips',len(set(p[0].split('#')[0] for p in homo_pad)))
# overlap between padded homo and strict/GP
gpset=set(GP)
print('padded hom whose missing are exactly k... overlap with GP obs-index not directly comparable')
# Also: for gap tracks, how many consecutive-available windows exist vs padded spans
# Mixed-label analysis
maj=[]; cent=[]; nlab=[]
for tid,s in MX:
    l=np.array(tk[tid]['labels'][s:s+8]); cnt=collections.Counter(l.tolist())
    m=max(cnt.values()); maj.append(m); cent.append(int(l[4])); nlab.append(len(cnt))
print('MX count',len(MX))
for th in [8,7,6,5,4]:
    print(' majority>=',th, sum(1 for m in maj if m>=th))
print(' center==majority', sum(1 for i,(tid,s) in enumerate(MX) if tk[tid]['labels'][s+4]==collections.Counter(tk[tid]['labels'][s:s+8]).most_common(1)[0][0]))
print(' n_labels dist',collections.Counter(nlab).most_common())
print(' maj dist',collections.Counter(maj).most_common())
# center label for MX distribution
print(' center label dist',collections.Counter(cent).most_common())
# one boundary: labels form at most 2 runs
runs=0
for tid,s in MX:
    l=tk[tid]['labels'][s:s+8]; r=1+sum(1 for i in range(1,8) if l[i]!=l[i-1]); runs+= (r==2)
print(' MX with <=2 runs',runs)
# class coverage for mixed center-policy new clips etc skip
# frame coverage baseline vs allstart
Ltot=0; covb=set(); cova=set()
for t in tracks:
    fr=t['frames']; L=len(fr); Ltot+=L
    for s in range(0,L-7):
        if (t['track_id'],s) in S:
            for i in range(s,s+8): cova.add((t['track_id'],i))
    for s in range(0,L-7,4):
        if (t['track_id'],s) in basekeys:
            for i in range(s,s+8): covb.add((t['track_id'],i))
print('track-frames total',Ltot,'baseline-covered',len(covb),round(len(covb)/Ltot,3),'allstart-covered',len(cova),round(len(cova)/Ltot,3))
# also frames in tracks L>=8 only
Ltot8=sum(len(t['frames']) for t in tracks if len(t['frames'])>=8)
print('frames in tracks L>=8',Ltot8,'base cov',len(covb),round(len(covb)/Ltot8,3),'allstart',len(cova),round(len(cova)/Ltot8,3))
# dropped frames per clip list