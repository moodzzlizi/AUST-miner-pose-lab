import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

D = Path(__file__).resolve().parent
checks = []

def ck(name, cond, detail=''):
    ok = bool(cond)
    checks.append({'check': name, 'pass': ok, 'detail': str(detail)})
    print(('PASS ' if ok else 'FAIL ') + name + ((' | ' + str(detail)) if detail else ''))

summ = json.loads((D / 'audit_summary.json').read_text(encoding='utf-8'))
classes = summ['class_names']
assert classes == ['walking','sitting','standing','operation','stoop','lean_against','tumble','climb_over']

# --- STGCN predictions ---
s42 = pd.read_csv(D / 'stgcn_oof_seed42_predictions.csv')
ck('stgcn seed42 rows == 1936', len(s42) == 1936, len(s42))
ck('stgcn seed42 clips == 97', s42.clip_id.nunique() == 97, s42.clip_id.nunique())
ck('stgcn seed42 window_id unique', s42.window_id.is_unique)
P = s42[[f'probs_{i}' for i in range(8)]].to_numpy()
ck('stgcn probs sum to 1', np.allclose(P.sum(1), 1.0, atol=1e-5), float(np.abs(P.sum(1)-1).max()))
ck('stgcn argmax == y_pred', (P.argmax(1) == s42.y_pred.to_numpy()).all())
ck('stgcn label_name matches y_true', (s42.label_name == s42.y_true.map(dict(enumerate(classes)))).all())
ck('stgcn pred_name matches y_pred', (s42.pred_name == s42.y_pred.map(dict(enumerate(classes)))).all())
ck('stgcn errors == 758', int(s42.error.sum()) == 758, int(s42.error.sum()))
ck('stgcn correct == 1178', int(s42.correct.sum()) == 1178, int(s42.correct.sum()))
ck('stgcn accuracy == 0.608471', abs(s42.correct.mean() - 0.6084710743801653) < 1e-12, s42.correct.mean())
ck('stgcn fold sizes 650/639/647', s42.fold.value_counts().sort_index().tolist() == [650,639,647], s42.fold.value_counts().sort_index().tolist())
ck('stgcn fold errors 242/219/297', s42.groupby('fold').error.sum().tolist() == [242,219,297], s42.groupby('fold').error.sum().tolist())
for sd in (43,44):
    x = pd.read_csv(D / f'stgcn_oof_seed{sd}_predictions.csv')
    ck(f'stgcn seed{sd} same 1936 window ids', list(x.window_id) == list(s42.window_id))
    ck(f'stgcn seed{sd} errors 770/716', int(x.error.sum()) == (770 if sd==43 else 716), int(x.error.sum()))

# --- MLP predictions ---
m43 = pd.read_csv(D / 'mlp_oldtest_seed43_predictions.csv')
ck('mlp seed43 rows == 4186', len(m43) == 4186, len(m43))
ck('mlp seed43 clips == 23', m43.clip_id.nunique() == 23, m43.clip_id.nunique())
MP = m43[[f'probs_{i}' for i in range(8)]].to_numpy()
ck('mlp probs sum to 1', np.allclose(MP.sum(1), 1.0, atol=1e-5))
ck('mlp argmax == y_pred', (MP.argmax(1) == m43.y_pred.to_numpy()).all())
ck('mlp errors == 1537', int(m43.error.sum()) == 1537, int(m43.error.sum()))
ck('mlp accuracy == 0.632824', abs(m43.correct.mean() - 0.6328236980410894) < 1e-12, m43.correct.mean())
ck('mlp v2 subset == 3938 / 15 clips', (int(m43.in_v2_window_clips.sum()) == 3938) and (m43.loc[m43.in_v2_window_clips == 1, 'clip_id'].nunique() == 15), (int(m43.in_v2_window_clips.sum()), m43.loc[m43.in_v2_window_clips == 1, 'clip_id'].nunique()))
for sd in (42,44):
    x = pd.read_csv(D / f'mlp_oldtest_seed{sd}_predictions.csv')
    ck(f'mlp seed{sd} rows 4186', len(x) == 4186)

# --- audit table & error lists ---
a = pd.read_csv(D / 'stgcn_oof_seed42_audit_table.csv')
ck('audit table 1936 x 68', a.shape == (1936, 68), a.shape)
mm = a.merge(s42[['window_id','y_true','y_pred','error']], on='window_id', suffixes=('_a','_s'))
ck('audit table same predictions (set+merge)', len(mm) == 1936 and set(a.window_id) == set(s42.window_id) and mm.y_true_a.eq(mm.y_true_s).all() and mm.y_pred_a.eq(mm.y_pred_s).all() and mm.error_a.eq(mm.error_s).all(), f'merged {len(mm)} rows; y_true/y_pred/error all equal')
ck('seed_n_correct dist', a.seed_n_correct.value_counts().sort_index().to_dict() == {0:472,1:247,2:334,3:883}, a.seed_n_correct.value_counts().sort_index().to_dict())
ck('all_seeds_wrong == (seed_n_correct==0)', (a.all_seeds_wrong == (a.seed_n_correct == 0)).all())
for f,n in [('error_cases_stgcn_seed42_all758.csv',758), ('error_cases_stgcn_seed42_top200.csv',200), ('error_cases_stgcn_seed42_allseeds_wrong.csv',472), ('error_cases_stgcn_seed42_highconf_ge090.csv',155)]:
    e = pd.read_csv(D / f)
    ck(f'{f} rows {n}', len(e) == n, len(e))
    ck(f'{f} all are errors', bool((e.label_name != e.pred_name).all()), int((e.label_name != e.pred_name).sum()))
e758 = pd.read_csv(D / 'error_cases_stgcn_seed42_all758.csv')
e200 = pd.read_csv(D / 'error_cases_stgcn_seed42_top200.csv')
ck('error_cases top200 is prefix of all758', e200.window_id.tolist() == e758.window_id.tolist()[:200])
ck('priority_rank contiguous 1..758', e758.priority_rank.tolist() == list(range(1, 759)))
ck('top200 tiers: A155 + B45', e200.priority_tier.value_counts().to_dict() == {'A_conf>=0.90':155, 'B_0.80-0.90':45}, e200.priority_tier.value_counts().to_dict())
tier_order = ['A_conf>=0.90','B_0.80-0.90','C_0.70-0.80','D_0.50-0.70','E_<0.50']
ck('tier counts 155/85/129/243/146', e758.priority_tier.value_counts().reindex(tier_order).tolist() == [155,85,129,243,146], e758.priority_tier.value_counts().reindex(tier_order).tolist())
ck('top200 all_seeds_wrong 165', int(e200.all_seeds_wrong.sum()) == 165, int(e200.all_seeds_wrong.sum()))
mt = pd.read_csv(D / 'error_cases_mlp_seed43_top200.csv')
ck('mlp top200 rows 200 / all errors', len(mt) == 200 and mt.priority_rank.tolist() == list(range(1,201)))
ck('mlp all errors file 1537', len(pd.read_csv(D / 'error_cases_mlp_seed43_all.csv')) == 1537)

# --- confusion matrices ---
cm = pd.read_csv(D / 'confusion_matrix_stgcn_seed42_counts.csv', index_col=0)
ck('stgcn confusion sums 1936', int(cm.values.sum()) == 1936, int(cm.values.sum()))
ck('stgcn confusion diag == 1178', int(np.trace(cm.values)) == 1178, int(np.trace(cm.values)))
cmn = pd.read_csv(D / 'confusion_matrix_stgcn_seed42_row_normalized.csv', index_col=0)
ck('row-normalized rows sum to 1 (4dp rounding)', np.allclose(cmn.sum(axis=1).to_numpy(dtype=float), 1.0, atol=5e-4), float(np.abs(cmn.sum(axis=1)-1).max()))

# --- concentration ---
c = pd.read_csv(D / 'error_concentration_by_clip_stgcn_seed42.csv')
ck('clip concentration rows 97; sums 1936/758', len(c) == 97 and c.n_windows.sum() == 1936 and c.n_errors.sum() == 758)
ck('clips zero-error 17; all-wrong 13', int((c.n_errors == 0).sum()) == 17 and int((c.error_rate >= 0.9999).sum()) == 13, (int((c.n_errors == 0).sum()), int((c.error_rate >= 0.9999).sum())))
cs = c.sort_values('n_errors', ascending=False)
ck('top5 error share .4657', abs(cs.n_errors.head(5).sum()/758 - 0.4657) < 1e-4, cs.n_errors.head(5).sum()/758)
ck('top10 error share .6161', abs(cs.n_errors.head(10).sum()/758 - 0.6161) < 1e-4, cs.n_errors.head(10).sum()/758)
tr = pd.read_csv(D / 'error_concentration_by_track_stgcn_seed42.csv')
ck('track concentration rows 506', len(tr) == 506, len(tr))
print('track columns:', list(tr.columns))

# --- strata / rare / calibration tables present ---
st = pd.read_csv(D / 'error_strata_stgcn_seed42.csv')
ck('strata has 15 factors', st.factor.nunique() == 15, st.factor.nunique())
ck('strata n sums to 1936 for every factor', bool((st.groupby('factor')['n'].sum() == 1936).all()), st.groupby('factor')['n'].sum().to_dict())
ck('strata factor error counts sum to 758', bool((st.groupby('factor').n_errors.sum() == 758).all()), st.groupby('factor').n_errors.sum().to_dict())
rs = pd.read_csv(D / 'rare_class_errors_stgcn_seed42.csv')
ck('rare stgcn 136 errors; classes 4', len(rs) == 136 and set(rs.label_name) == {'operation','stoop','tumble','climb_over'}, (len(rs), set(rs.label_name)))
ck('rare stgcn all3wrong 108', int(rs.all_seeds_wrong.sum()) == 108, int(rs.all_seeds_wrong.sum()))
rm = pd.read_csv(D / 'rare_class_errors_mlp_seed43.csv')
ck('rare mlp 373 errors; classes 4', len(rm) == 373 and set(rm.label_name) == {'operation','stoop','tumble','climb_over'}, (len(rm), set(rm.label_name)))
cb = pd.read_csv(D / 'confidence_bins_stgcn_seed42.csv')
print('conf bin columns:', list(cb.columns))
ck('conf bins sum n 1936, errors 758', cb.n.sum() == 1936 and cb.n_errors.sum() == 758, (cb.n.sum(), cb.n_errors.sum()))
ck('model_metrics_summary rows 7', len(pd.read_csv(D / 'model_metrics_summary.csv')) == 7)

# --- contact sheet ---
idx = pd.read_csv(D / 'error_contact_sheet_index.csv')
man = json.loads((D / 'error_contact_sheet_manifest.json').read_text(encoding='utf-8'))
ck('contact index 48 unique windows', len(idx) == 48 and idx.window_id.nunique() == 48, len(idx))
ck('contact windows all among all758 errors', set(idx.window_id) <= set(e758.window_id))
ck('contact manifest 8 pages / 48 cases', man['pages'] == 8 and man['cases_rendered'] == 48 and len(man['page_files']) == 8)
ck('contact page fill 6 each', idx.page.value_counts().sort_index().tolist() == [6]*8, idx.page.value_counts().sort_index().tolist())
for f in man['page_files']:
    p = D / f
    im = Image.open(p)
    ck(f'{f} size 1800x1630', im.size == (1800, 1630), im.size)
ck('contact conf range .279-.999', abs(idx.model_conf.min() - 0.278829) < 1e-5 and abs(idx.model_conf.max() - 0.998891) < 1e-5, (idx.model_conf.min(), idx.model_conf.max()))
ck('contact seeddist 0:32,1:10,2:6', idx.seed_n_correct.value_counts().sort_index().to_dict() == {0:32,1:10,2:6}, idx.seed_n_correct.value_counts().sort_index().to_dict())

# --- required deliverables ---
req = ['stgcn_oof_seed42_predictions.csv','mlp_oldtest_seed43_predictions.csv','audit_report.md','audit_summary.json', 'error_contact_sheet_manifest.json'] + man['page_files'] + ['verify_outputs.py']
missing = [f for f in req if not (D / f).exists()]
ck('required deliverables exist', not missing, missing)
rep = (D / 'audit_report.md').read_text(encoding='utf-8')
ck('audit_report.md non-trivial', len(rep) > 10000, len(rep))

out = {'all_pass': all(c['pass'] for c in checks), 'n_checks': len(checks), 'n_pass': sum(c['pass'] for c in checks), 'checks': checks}
(D / 'verification_checks.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print()
print(json.dumps({'all_pass': out['all_pass'], 'n_checks': out['n_checks'], 'n_pass': out['n_pass']}, ensure_ascii=False))
if not out['all_pass']:
    raise SystemExit(1)
