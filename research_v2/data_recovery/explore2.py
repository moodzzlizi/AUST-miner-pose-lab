
import json, re, collections
from pathlib import Path
import numpy as np
ROOT=Path(r'D:\kuangshan')
tracks=[json.loads(l) for l in (ROOT/'stgcn_work'/'track_inventory_v2.jsonl').open(encoding='utf-8')]
wins=[json.loads(l) for l in (ROOT/'data'/'stgcn_dslmf_v2'/'windows_metadata.jsonl').open(encoding='utf-8')]
byclip=collections.defaultdict(list)
for t in tracks: byclip[t['clip_id']].append(t)
bw=collections.Counter(w['clip_id'] for w in wins)
raw=collections.defaultdict(set)
def parse(stem):
    m=re.fullmatch(r'(p|zt)(\d+)-(\d+)',stem)
    if m: return m.group(1)+m.group(2), int(m.group(3))
    if stem.isdigit(): return 'numeric', int(stem)
for sp in ['train','val']:
    for f in (ROOT/'rtmpose_skeleton'/'rtmpose_skeleton'/sp).glob('*.json'):
        c,fr=parse(f.stem); raw[c].add(fr)

def allstart(t):
    fr=t['frames']; lab=t['labels']; L=len(fr); out=[]
    for s in range(0,L-7):
        f=fr[s:s+8]; l=lab[s:s+8]
        out.append((s,bool((np.diff(f)==1).all()),len(set(l))==1))
    return out
S=set(); GP=[]; MX=[]
for t in tracks:
    for s,con,homo in allstart(t):
        key=(t['track_id'],s)
        if con and homo: S.add(key)
        elif homo: GP.append((t['track_id'],s))
        elif con: MX.append((t['track_id'],s))
noc=[c for c in raw if c not in bw]
print('--- no-baseline clips detail')
oth=[]
for c in sorted(noc):
    ts=byclip.get(c,[]); n=len(ts); Ls=[len(t['frames']) for t in ts]
    kind=None
    if max(Ls)<8: kind='short'
    else:
        hasst=any((t['track_id'],s) in S for t in ts for s in range(0,len(t['frames'])-7))
        hasgp=any((t['track_id'],s) in set(GP) for t in ts for s in range(0,len(t['frames'])-7))
        hasmx=any((t['track_id'],s) in set(MX) for t in ts for s in range(0,len(t['frames'])-7))
        if hasst: kind='missed_by_stride'
        elif hasgp and hasmx: kind='gap_and_mixed'
        elif hasgp: kind='gap_only'
        elif hasmx: kind='mixed_only'
        else: kind='other'
    if kind not in ('short',): print(c,kind,'frames_raw',len(raw[c]),'tracks',n,'maxL',max(Ls),'nL>=8',sum(1 for x in Ls if x>=8))
print('--- short clips frame counts')
short=sorted([c for c in noc if max([len(t['frames']) for t in byclip.get(c,[{'frames':[]}])])<8])
print(collections.Counter(len(raw[c]) for c in short).most_common(20))
print('short clips',short)
# class distribution for new candidate windows (allstart S minus baseline)
basekeys={(w['track_id'],w['start_index']) for w in wins}
tk={t['track_id']:t for t in tracks}
newS=[k for k in S if k not in basekeys]
cls=collections.Counter(tk[k[0]]['labels'][k[1]] for k in newS)
print('newS class',[cls.get(i,0) for i in range(8)],'n',len(newS))
cls2=collections.Counter(tk[k[0]]['labels'][k[1]] for k in GP)
print('GP class',[cls2.get(i,0) for i in range(8)],'n',len(GP))
cls3=collections.Counter(tk[k[0]]['labels'][k[1]] for k in MX)
print('MX start-label class',[cls3.get(i,0) for i in range(8)])
print('GP new clips',sorted(set(k[0].split('#')[0] for k in GP)-set(bw)))
print('MX new clips',sorted(set(k[0].split('#')[0] for k in MX)-set(bw)))
# class coverage of newly covered clips
for c in sorted(set(k[0].split('#')[0] for k in newS+GP+MX)-set(bw)):
    labs=collections.Counter(tk[k[0]]['labels'][k[1]] for k in newS+GP+MX if k[0].split('#')[0]==c)
    print('newclip',c,'rawframes',len(raw[c]),'tracks',len(byclip[c]),'candlabs',dict(labs))
print('--- short clips with raw frames>=8')
for c in short:
    if len(raw[c])>=8:
        ts=byclip[c]; print(c,'rawframes',len(raw[c]),'track Ls',sorted([len(t['frames']) for t in ts],reverse=True)[:10], 'gaps in raw frames', np.diff(sorted(raw[c])).tolist())
print('--- other clips detail')
for c in ['p33','p80']:
    for t in byclip[c]:
        if len(t['frames'])>=8:
            print(c,t['track_id'],'frames',t['frames'],'labels',t['labels'])
