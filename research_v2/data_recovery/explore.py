
import json, re, collections
from pathlib import Path
import numpy as np
ROOT=Path(r'D:\kuangshan')
inv=ROOT/'stgcn_work'/'track_inventory_v2.jsonl'
tracks=[json.loads(l) for l in inv.open(encoding='utf-8')]
wins=[json.loads(l) for l in (ROOT/'data'/'stgcn_dslmf_v2'/'windows_metadata.jsonl').open(encoding='utf-8')]
print('tracks',len(tracks),'wins',len(wins),'clips with wins',len(set(w['clip_id'] for w in wins)))
# raw clip inventory
def parse(stem):
    m=re.fullmatch(r'(p|zt)(\d+)-(\d+)',stem)
    if m: return m.group(1)+m.group(2), int(m.group(3))
    if stem.isdigit(): return 'numeric', int(stem)
    return None,None
raw=collections.defaultdict(set); seen=0
for sp in ['train','val']:
    for f in (ROOT/'rtmpose_skeleton'/'rtmpose_skeleton'/sp).glob('*.json'):
        c,fr=parse(f.stem); raw[c].add(fr); seen+=1
print('raw clips',len(raw),'files',seen,'frames',sum(len(v) for v in raw.values()))
print('raw clips >=8 frames',sum(1 for c,v in raw.items() if len(v)>=8))
# per clip track stats
byclip=collections.defaultdict(list)
for t in tracks: byclip[t['clip_id']].append(t)
print('clips with tracks',len(byclip),'clips missing from byclip vs raw',len(set(raw)-set(byclip)))
# baseline windows per clip
bw=collections.Counter(w['clip_id'] for w in wins)
print('win clips',len(bw))
# track length distribution
Ls=np.array([len(t['frames']) for t in tracks])
print('track L quantiles',np.percentile(Ls,[0,25,50,75,90,95,99,100]),'L>=8',int((Ls>=8).sum()),'L<8',int((Ls<8).sum()))
# candidate scans
def all_start_windows(t):
    fr=t['frames']; lab=t['labels']; L=len(fr); out=[]
    for s in range(0,L-7):
        f=fr[s:s+8]; l=lab[s:s+8]
        gaps=np.diff(f); consec=bool((gaps==1).all()); homo=len(set(l))==1
        out.append((s,consec,homo,int(gaps.max()) if len(gaps) else 0,int((gaps>1).sum())))
    return out
strict_starts=set(); gap_pure=[]; mixed=[]; mixed_gap=[]; perclip=collections.defaultdict(lambda: dict(strict=0,gap_pure=0,mixed=0))
for t in tracks:
    a=all_start_windows(t)
    if not a: continue
    for s,consec,homo,mg,ng in a:
        if consec and homo:
            strict_starts.add((t['track_id'],s)); perclip[t['clip_id']]['strict']+=1
        elif homo and not consec:
            gap_pure.append((t['track_id'],s,ng,mg)); perclip[t['clip_id']]['gap_pure']+=1
        elif homo==False and consec:
            mixed.append((t['track_id'],s)); perclip[t['clip_id']]['mixed']+=1
        else:
            mixed_gap.append((t['track_id'],s))
print('allstart strict windows',len(strict_starts),'baseline',len(wins),'baseline subset?',all((w['track_id'],w['start_index']) in strict_starts for w in wins))
print('gap_pure',len(gap_pure),'mixed(consec)',len(mixed),'mixed+gap',len(mixed_gap))
print('strict clips',len(set(t.split('__')[0] for t,_ in strict_starts)) if False else '')
# clips with any strict allstart
strictclips=set(); 
for tid,s in strict_starts: strictclips.add(tid.split('#')[0])
print('strict allstart clips',len(strictclips),'new clips vs baseline',sorted(strictclips-set(bw)))
# distribution gap
gc=collections.Counter((ng,mg) for _,_,ng,mg in gap_pure); print('gap_pure by (n_gaps,max_gap)',gc.most_common(15))
# clips gap_pure only
gapclips=set(tid.split('#')[0] for tid,s,_,_ in gap_pure)
print('clips with gap_pure',len(gapclips),'new',len(gapclips-strictclips), sorted(gapclips-strictclips)[:50])
mc=set(tid.split('#')[0] for tid,s in mixed)
print('clips with mixed consec',len(mc),'new',len(mc-strictclips),sorted(mc-strictclips)[:50])
# clip taxonomy baseline==0
noc=[c for c in raw if c not in bw]
print('clips no baseline windows',len(noc))
cause=collections.Counter()
for c in noc:
    ts=byclip.get(c,[])
    if not ts: cause['no_tracks']+=1; continue
    if max(len(t['frames']) for t in ts)<8: cause['max_track_lt8']+=1; continue
    # any allstart strict?
    hasst=any((t['track_id'],s) in strict_starts for t in ts for s in range(0,len(t['frames'])-7))
    if hasst: cause['MISSED_BY_STRIDE']+=1
    else:
        hasgp=any(perclip[c]['gap_pure']>0 for _ in [0])
        hasmx=perclip[c]['mixed']>0
        if hasgp and hasmx: cause['gap_and_mixed']+=1
        elif hasgp: cause['gap_only']+=1
        elif hasmx: cause['mixed_only']+=1
        else: cause['other']+=1
print('noc clips taxonomy',cause)
print('strict new windows due to phase',len(strict_starts)-len(wins),'new clips',len(strictclips-set(bw)))
# baseline accepted only at stride 4? confirm starts divisible by4 and rejection counts
print('all baseline start%4==0', all(w['start_index']%4==0 for w in wins))
