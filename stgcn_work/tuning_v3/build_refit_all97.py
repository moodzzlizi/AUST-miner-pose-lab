from pathlib import Path
import numpy as np, pickle, json, hashlib, shutil, datetime
src=Path(r'D:/kuangshan/data/stgcn_dslmf_v2')
out=Path(r'D:/kuangshan/stgcn_work/tuning_v3/refit_all97')
out.mkdir(parents=True, exist_ok=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
xs=[]; ys=[]; names=[]; counts={}
for sp in ['train','val','test']:
    x=np.load(src/f'{sp}_data.npy', allow_pickle=False)
    with open(src/f'{sp}_label.pkl','rb') as f: nm, lab=pickle.load(f)
    assert x.shape==(len(lab),4,8,14,1), (sp,x.shape,len(lab))
    xs.append(x); ys.extend(map(int,lab)); names.extend(nm); counts[sp]=len(lab)
x=np.concatenate(xs,axis=0).astype(np.float32,copy=False)
y=np.asarray(ys,dtype=np.int64)
assert x.shape[0]==1936 and len(set(names))==1936 and len(y)==1936
assert np.isfinite(x).all()
for pre in ['train','val']:
    np.save(out/f'{pre}_data.npy', x)
    with open(out/f'{pre}_label.pkl','wb') as f: pickle.dump((list(names), y.tolist()), f)
meta=json.loads((src/'dataset_meta.json').read_text(encoding='utf-8'))
meta['dataset_name']='stgcn_dslmf_v2_refit_all97_view'
meta['refit_view']={'purpose':'final all-97-clip refit after CV model selection','all_rows':1936,'all_clips':97,'train_is_all_rows':True,'val_is_duplicate_of_train_for_trainer_interface_only':True,'do_not_report_val_metrics':True,'source_split_counts':counts,'source':'data/stgcn_dslmf_v2 (all three splits concatenated train+val+test)','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'note':'For fixed-epoch refit use last_model.pth. Any val/test metric on this directory is training-fit, not held-out.'}
meta['split_summary']={'train':{'windows':1936,'clips':97},'val':{'windows':1936,'clips':97}} 
try:
    meta['original_split_summary']={'train':int(counts['train']),'val':int(counts['val']),'test':int(counts['test'])}
except: pass
# keep original split_summary under original_split_summary_full to avoid loss
orig=json.loads((src/'dataset_meta.json').read_text(encoding='utf-8'))
meta['original_split_summary_full']=orig.get('split_summary')
(out/'dataset_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
manifest={'format':'stgcn-refit-all97-view-v1','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_dir':str(src).replace('\\','/'),'rows':1936,'clips':97,'class_counts':np.bincount(y,minlength=8).astype(int).tolist(),'name_order_hash':hashlib.sha256('\n'.join(names).encode()).hexdigest(),'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in [out/'train_data.npy',out/'train_label.pkl',out/'val_data.npy',out/'val_label.pkl',out/'dataset_meta.json']},'warnings':['This is a final-refit view, not an evaluation dataset.','Validation arrays duplicate the training arrays solely for the trainer interface; all metrics on this view are fit diagnostics.','Use last_model.pth (epoch 24) for the full-data model; best_model.pth is not a held-out selection.']}
(out/'refit_view_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('OK', x.shape, y.tolist().count(0), manifest['class_counts'], manifest['name_order_hash'][:16])
print(out/'refit_view_manifest.json')
