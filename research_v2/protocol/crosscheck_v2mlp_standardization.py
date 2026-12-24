import json, hashlib, importlib.util, numpy as np, sys, datetime
spec=importlib.util.spec_from_file_location('v2mlp', r'D:\kuangshan\research_v2\mlp\cv_train_mlp.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
data=r'D:\kuangshan\data\mlp_dslmf_v1'
X=np.load(data+r'\features.npy'); meta=json.load(open(data+r'\dataset_meta.json'))
proto=json.load(open(r'D:\kuangshan\research_v2\protocol\mlp_folds.json'))
ours=json.load(open(r'D:\kuangshan\research_v2\protocol\mlp_fold_standardization.json'))
per={}; md=0.0
for f in range(3):
    tr=np.asarray(proto['train_row_indices'][str(f)],dtype=np.int64); va=np.asarray(proto['val_row_indices'][str(f)],dtype=np.int64)
    Xn, doc = m.build_fold_features(X, np.zeros(len(X),dtype=np.int64), tr, va, meta)
    o=ours['per_fold'][str(f)]
    exp={'mean_x':o['mean_x'],'std_x':o['std_x'],'mean_y':o['mean_y'],'std_y':o['std_y']}
    got={'mean_x':float(doc['fold_train_mean'][0]),'std_x':float(doc['fold_train_std'][0]),'mean_y':float(doc['fold_train_mean'][1]),'std_y':float(doc['fold_train_std'][1])}
    d=max(abs(got[k]-exp[k]) for k in exp); md=max(md,d)
    per[str(f)]={'v2mlp':got,'protocol':exp,'max_abs_diff':d,'n_train_valid_points_v2mlp':int(doc['n_train_valid_points']),'n_train_valid_points_protocol':int(o['n_train_valid_points']),'equivalent_to_original_flag':bool(doc['equivalent_to_original'])}
out={'schema':'v2-mlp-standardization-crosscheck-v1','created_utc':datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
 'source':'research_v2/mlp/cv_train_mlp.py:build_fold_features called directly on full features.npy, labels placeholder, fold train/val row indices from mlp_folds.json, dataset_meta.json',
 'note':'equivalent_to_original=False is expected: it compares refitted fold features with the OLD train-107-standardized features.npy, which is exactly the leakage this refit removes.',
 'all_match':md<=1e-12,'max_abs_diff':md,'per_fold':per}
json.dump(out, open(r'D:\kuangshan\research_v2\protocol\v2mlp_standardization_crosscheck.json','w'), indent=1)
print('wrote crosscheck; all_match',out['all_match'],'max_abs_diff',md)