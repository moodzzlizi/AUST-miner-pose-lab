import json
s=json.load(open(r'D:\kuangshan\research_v2\stgcn\summary.json',encoding='utf-8'))
al=s['seed42_screen']['alphas']; base=s['baseline']['seed42']
ks=['0.50','0.75','1.00']
print('TABLE1')
print('| 方案 | pooled Acc | pooled macro-F1 | mean-fold macro-F1 | mean-fold Acc |')
print('|---|---|---|---|---|')
print('| AUG 基线 (seed42) | %.4f | %.4f | %.4f | %.4f |'%(base['pooled_accuracy'],base['pooled_macro_f1'],base['mean_fold_macro_f1'],base['mean_fold_accuracy']))
for k in ks:
    v=al[k]; print('| alpha=%s | %.4f | %.4f | %.4f | %.4f |'%(k,v['pooled_accuracy'],v['pooled_macro_f1'],v['mean_fold_macro_f1'],v['mean_fold_accuracy']))
print('TABLE2')
for k in ks:
    v=al[k]; c=v['criteria']; print('|',k,'| %+.2f | %+.2f | %d/3 | %+.2f | %d | %s |'%(v['mean_fold_macro_f1_gain_pp'],v['pooled_macro_f1_gain_pp'],v['n_folds_improved'],v['pooled_accuracy_delta_pp'],len(v['rare_classes_improved']),'PASS' if v['gate_pass'] else 'FAIL'))
print('TABLE3')
for i in range(3):
    pf=base['per_fold_macro_f1'][i]; pa=base['per_fold_accuracy'][i]
    print('| baseline | %d | %d | %.4f | - | %.4f | - | - |'%(i,[650,639,647][i],pf,pa))
for k in ks:
    for p in al[k]['per_fold']:
        print('| alpha=%s | %d | %d | %.4f | %+.2f | %.4f | %+.2f | %d |'%(k,p['fold'],p['n_samples'],p['macro_f1'],p['macro_f1_delta_pp'],p['accuracy'],p['accuracy_delta_pp'],p['best_epoch']))
print('TABLE4')
names=list(al['0.50']['per_class'].keys())
print('| class | support | base F1 | base recall | α0.50 F1 | ΔF1 pp | Δrecall pp | α0.75 F1 | ΔF1 pp | Δrecall pp | α1.00 F1 | ΔF1 pp | Δrecall pp |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for n in names:
    row=[n,str(al['0.50']['per_class'][n]['support']),'%.3f'%al['0.50']['per_class'][n]['baseline_f1'],'%.3f'%al['0.50']['per_class'][n]['baseline_recall']]
    for k in ks:
        c=al[k]['per_class'][n]; row += ['%.3f'%c['f1'],'%+.2f'%c['f1_delta_pp'],'%+.2f'%c['recall_delta_pp']]
    print('| '+' | '.join(row)+' |')
print('TABLE5')
import re
raw={'0.50':[.0839,.0631,.0408,.1796,.1562,.0709,.25,.4472],'0.75':[.0243,.0159,.0082,.0761,.0617,.0189,.125,.2991],'1.00':[.007,.004,.0017,.0323,.0244,.005,.0625,.2]}
cnt=[142,251,601,31,41,199,16,5]
print('| class | n | w 0.50 | w 0.75 | w 1.00 |')
print('|---|---|---|---|---|')
for i,n in enumerate(names): print('| %s | %d | %s | %s | %s |'%(n,cnt[i],raw['0.50'][i],raw['0.75'][i],raw['1.00'][i]))
print('TABLE6')
print('| class | α0.50 p | E | eff× | α0.75 p | E | eff× | α1.00 p | E | eff× |')
print('|---|---|---|---|---|---|---|---|---|---|')
v=json.load(open(r'D:\kuangshan\research_v2\stgcn\sampling_verification.json',encoding='utf-8'))
for i,n in enumerate(names):
    vals=[]
    for k,kk in zip(ks,['fold0_alpha0.5','fold0_alpha0.75','fold0_alpha1.0']):
        d=v[kk]; vals += ['%.4f'%(d['expected_draws'][i]/sum(d['expected_draws'])),'%.1f'%d['expected_draws'][i],'%.3f'%d['effective_multiplier'][i]]
    print('| %s | %s |'%(n,' | '.join(vals)))
print('TABLE7')
for k,kk in zip(ks,['fold0_alpha0.5','fold0_alpha0.75','fold0_alpha1.0']):
    d=v[kk]; print(k, 'realized', d['realized_mean_30ep'], 'maxrel', d['max_abs_rel_err_mean_vs_expected'])