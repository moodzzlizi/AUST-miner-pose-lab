from pathlib import Path
import json, pickle, numpy as np
from collections import defaultdict
root=Path(r'D:\kuangshan\data\stgcn_dslmf_v2')
meta=json.loads((root/'dataset_meta.json').read_text(encoding='utf-8'))
manifest=json.loads((root/'split_manifest.json').read_text(encoding='utf-8'))
wins=[json.loads(x) for x in (root/'windows_metadata.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
errors=[]
def chk(x,msg):
    if not x: errors.append(msg)
splits=['train','val','test']
chk(meta['num_classes']==8 and len(meta['class_names'])==8,'class metadata')
chk(meta['T']==8 and meta['num_keypoints']==14 and meta['M']==1,'T/V/M metadata')
chk(meta['channels']==['x_std','y_std','confidence','valid_mask'],'channels metadata')
by={}
arrs={}
for sp in splits:
    arr=np.load(root/(sp+'_data.npy'))
    arrs[sp]=arr
    with open(root/(sp+'_label.pkl'),'rb') as f: names,labels=pickle.load(f)
    rows=sorted([w for w in wins if w['split']==sp],key=lambda w:w['index_in_split'])
    by[sp]=rows
    chk(arr.dtype==np.float32,f'{sp} dtype')
    chk(arr.shape==(len(rows),4,8,14,1),f'{sp} shape {arr.shape} len {len(rows)}')
    chk(arr.shape[0]==len(names)==len(labels),f'{sp} pkl length')
    chk(np.isfinite(arr).all(),f'{sp} finite')
    chk([w['window_id'] for w in rows]==list(names),f'{sp} window id order')
    chk([int(w['label']) for w in rows]==list(map(int,labels)),f'{sp} label order')
    chk([w['index_in_split'] for w in rows]==list(range(len(rows))),f'{sp} index map')
    for i,w in enumerate(rows):
        f=w['frame_ids']; chk(len(f)==8 and np.diff(f).tolist()==[1]*7,f'{sp} {i} nonconsecutive {w["window_id"]}')
        chk(w['track_id']==w['window_id'].split('__')[0],f'{sp} {i} track id mismatch')
        chk(w['clip_id']==w['track_id'].split('#')[0],f'{sp} {i} clip id mismatch')
        chk(w['center_frame_id']==f[4],f'{sp} {i} center frame')
        chk(w['label_consistent'] and w['n_labels']==1 and w['n_gaps']==0 and w['max_gap']==1,f'{sp} {i} window invariant metadata')
        chk(w['label_name']==meta['class_names'][w['label']],f'{sp} {i} class name')
    chk(len({w['window_id'] for w in rows})==len(rows),f'{sp} duplicate window ids')
    mask=arr[:,3,:,:,0]; conf=arr[:,2,:,:,0]
    chk(set(np.unique(mask).tolist())<=set([0.0,1.0]),f'{sp} mask nonbinary')
    chk((mask>=0).all() and (mask<=1).all(),f'{sp} mask range')
    chk((conf>=0).all() and (conf<=1).all(),f'{sp} conf range')
    inv=mask<0.5
    chk(np.all(arr.transpose(0,2,3,4,1)[inv]==0),f'{sp} invalid channels not zero')
    chk(np.all(arr[:,0][mask>0.5]==arr[:,0][mask>0.5]),f'{sp} finite train points')
# global uniqueness and clip disjointness
chk(len({w['window_id'] for w in wins})==len(wins),'duplicate window ids globally')
csets={sp:{w['clip_id'] for w in by[sp]} for sp in splits}
for i,a in enumerate(splits):
    for b in splits[i+1:]: chk(not (csets[a]&csets[b]),f'clip leaks {a} {b}: {csets[a]&csets[b]}')
chk(sum(len(csets[s]) for s in splits)==len(set().union(*csets.values())),'clip appears twice summary')
chk(set(meta['clip_identity_assumption'])>set(),'assumption placeholder')
mop=manifest.get('clip_to_split') or manifest.get('clip_to_split') or {}
if mop: chk(all(mop[c]==sp for sp in splits for c in csets[sp]),'manifest clip map mismatch')
# standardization is computed over training valid points only
tr=arrs['train']; vm=tr[:,3,:,:,0]>0.5
st={'mean_x':float(tr[:,0,:,:,0][vm].mean()),'std_x':float(tr[:,0,:,:,0][vm].std()),'mean_y':float(tr[:,1,:,:,0][vm].mean()),'std_y':float(tr[:,1,:,:,0][vm].std())}
exp=meta['coordinate_normalization']['standardization_train_only']
chk(abs(st['mean_x'])<1e-5 and abs(st['mean_y'])<1e-5,'train valid x/y mean not 0 after std')
chk(abs(st['std_x']-1)<1e-4 and abs(st['std_y']-1)<1e-4,'train valid x/y std not 1 after std')
# counts
summary={}
for sp in splits:
    arr=arrs[sp]; mask=arr[:,3,:,:,0]>0.5; conf=arr[:,2,:,:,0]
    labels=[w['label'] for w in by[sp]]
    counts=np.bincount(labels,minlength=8).tolist()
    perclassclips={i:sorted({w['clip_id'] for w in by[sp] if w['label']==i}) for i in range(8)}
    summary[sp]={'shape':list(arr.shape),'dtype':str(arr.dtype),'windows':len(by[sp]),'clips':len(csets[sp]),'class_counts':counts,'valid_mask_ratio':float(mask.mean()),'invalid_keypoints':int((~mask).sum()),'conf_mean_valid':float(conf[mask].mean()),'conf_quantiles_valid':[float(x) for x in np.quantile(conf[mask],[0,.05,.25,.5,.75,.95,1])],'mean_valid_ratio_per_window_min':float(min(w['valid_ratio'] for w in by[sp])),'clips_per_class':perclassclips}
summary['overall']={'n_windows':len(wins),'valid_points':int(sum((arrs[s][:,3,:,:,0]>0.5).sum() for s in splits)),'invalid_points':int(sum((arrs[s][:,3,:,:,0]<0.5).sum() for s in splits))}
summary['class_clips_rare']={i:{sp:summary[sp]['clips_per_class'][i] for sp in splits} for i in [3,6,7]}
vr=[w['valid_ratio'] for w in wins]; vs=meta.get('valid_ratio_summary',{}); chk(abs(vs.get('min',-1)-min(vr))<1e-9 and abs(vs.get('max',-1)-max(vr))<1e-9 and abs(vs.get('mean',-1)-float(np.mean(vr)))<1e-9,'metadata valid_ratio_summary mismatch')
summary['valid_ratio_summary']=vs
summary['standardization_observed_train_valid']=st
summary['standardization_meta']=exp
summary['checks_errors']=errors
summary['all_checks_passed']=not errors
out=Path(r'D:\kuangshan\stgcn_work\dataset_validation_v2.json'); out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('CHECKS_OK',not errors,'errors',errors[:20])
for sp in splits: print(sp,summary[sp]['shape'],summary[sp]['class_counts'],'valid',summary[sp]['valid_mask_ratio'],'invalid',summary[sp]['invalid_keypoints'])
print('rare clips',json.dumps(summary['class_clips_rare'],ensure_ascii=False))
print('observed standard',st); print('meta std',exp)