#!/usr/bin/env python
"""v2-data: loss accounting + recovery candidate statistics for stgcn_dslmf_v2.

Read-only over raw skeleton filenames, track_inventory_v2.jsonl, windows_metadata.jsonl
and tuning_v3/cv_folds.json.  Writes only recovery_stats.json + clip_recovery_table.csv
inside research_v2/data_recovery/.

Candidate families (all keep track identity & label meaning; no interpolation):
  A  strict_dense        : all starts on track, same strict rules (consecutive + homogeneous)
  G  gap_obs             : T consecutive *observations* on same track, homogeneous labels,
                           adjacent frame ids may gap (span>7) -> temporal spacing distorted
  P  gap_pad             : frame-span [a,a+7] windows, missing frames filled with zero row +
                           valid_mask=0 (time axis preserved); observed labels homogeneous
  M  mixed_boundary      : consecutive mixed-label windows with fixed label rule
                           (center / majority>=k)
  R  tracking reconnect  : separate script tracking_sensitivity.py
"""
import json, csv, re, collections
from pathlib import Path
import numpy as np

ROOT = Path(r'D:\kuangshan')
OUT = ROOT / 'research_v2' / 'data_recovery'
DATA = ROOT / 'data' / 'stgcn_dslmf_v2'
CV = ROOT / 'stgcn_work' / 'tuning_v3' / 'cv_folds.json'
CLASSES = ['walking','sitting','standing','operation','stoop','lean_against','tumble','climb_over']


def parse_stem(stem):
    m = re.fullmatch(r'(p|zt)(\d+)-(\d+)', stem)
    if m:
        return m.group(1) + m.group(2), int(m.group(3))
    if stem.isdigit():
        return 'numeric', int(stem)
    raise ValueError(stem)


def binc(arr, n=8):
    return [int(x) for x in np.bincount(np.asarray(arr, dtype=np.int64), minlength=n)[:n]] if len(arr) else [0]*n


def main():
    tracks = [json.loads(l) for l in (ROOT/'stgcn_work'/'track_inventory_v2.jsonl').open(encoding='utf-8')]
    wins = [json.loads(l) for l in (DATA/'windows_metadata.jsonl').open(encoding='utf-8')]
    cv = json.loads(CV.read_text(encoding='utf-8'))
    tk = {t['track_id']: t for t in tracks}
    clip_split = {}
    for i, r in enumerate(wins):
        clip_split[r['clip_id']] = r['split']
    clip_fold = cv['clip_to_fold']

    raw = collections.defaultdict(set)
    for sp in ['train', 'val']:
        for f in (ROOT/'rtmpose_skeleton'/'rtmpose_skeleton'/sp).glob('*.json'):
            c, fr = parse_stem(f.stem); raw[c].add(fr)
    clips_all = sorted(raw)
    byclip = collections.defaultdict(list)
    for t in tracks:
        byclip[t['clip_id']].append(t)

    # verify baseline definition from inventory
    assert len(wins) == 1936 and len(set(w['clip_id'] for w in wins)) == 97
    base = {}
    for w in wins:
        base[(w['track_id'], w['start_index'])] = w
    for (tid, s), w in base.items():
        fr = tk[tid]['frames'][s:s+8]
        assert fr == w['frame_ids'], (tid, s)
        assert all(a == b for a, b in zip(tk[tid]['labels'][s:s+8], [w['label']]*8))

    base_lab = {k: int(w['label']) for k, w in base.items()}
    S = {}        # strict dense all-start
    G_all = {}    # gap tolerant observed-index
    M_all = {}    # mixed consecutive
    MXG = {}      # mixed + gap
    PAD = {}      # padded frame-span by n_missing
    for t in tracks:
        tid = t['track_id']; fr = t['frames']; lab = t['labels']; L = len(fr)
        for s in range(0, L-7):
            f = fr[s:s+8]; l = lab[s:s+8]
            d = np.diff(f)
            con = bool((d == 1).all()); homo = len(set(l)) == 1
            key = (tid, s)
            if con and homo:
                S[key] = int(l[0])
            elif homo:
                G_all[(tid, s, 'G')] = int(l[0])
            elif con:
                M_all[(tid, s, 'M')] = int(l[0])
            else:
                MXG[(tid, s, 'X')] = int(l[0])
        if L >= 8:
            fmap = {f: (lab[i], i) for i, f in enumerate(fr)}
            for a in range(fr[0], fr[-1]-7+1):
                obs = [fmap.get(x) for x in range(a, a+8)]
                nm = sum(o is None for o in obs)
                if nm == 0:
                    continue
                labs = [o[0] for o in obs if o is not None]
                if len(set(labs)) == 1:
                    PAD.setdefault(nm, {})[(tid, a, 'P')] = int(labs[0])

    # helper: candidate dict -> summary
    def summarize(keys_labels, name):
        tids = [k[0] for k in keys_labels]
        clips = set(t.split('#')[0] for t in tids)
        labs = list(keys_labels.values())
        newclips = clips - set(clip_split)
        existing = [k for k in keys_labels if k[0].split('#')[0] in clip_split]
        newc = [k for k in keys_labels if k[0].split('#')[0] not in clip_split]
        return {
            'name': name, 'windows': len(keys_labels), 'clips': len(clips),
            'new_clips_vs_baseline': sorted(newclips),
            'n_new_clips_vs_baseline': len(newclips),
            'windows_in_baseline_97clips': len(existing),
            'windows_in_new_clips': len(newc),
            'class_window_counts': binc(labs),
            'class_clip_coverage': [int(sum(1 for c in clips if any(c == k[0].split('#')[0] and keys_labels[k] == ci for k in list(keys_labels)[:0]))) for ci in []] if False else None,
        }

    # clip x class coverage helper
    def coverage(keys_labels):
        d = collections.defaultdict(set)
        for k, l in keys_labels.items():
            d[l].add(k[0].split('#')[0])
        return [len(d[i]) for i in range(8)]

    def full_summary(keys_labels, name):
        s = summarize(keys_labels, name)
        s['class_clip_coverage'] = coverage(keys_labels)
        return s

    # subsets
    S_new = {k: v for k, v in S.items() if k not in base}
    S_new_existing = {k: v for k, v in S_new.items() if k[0].split('#')[0] in clip_split}
    S_new_newclips = {k: v for k, v in S_new.items() if k[0].split('#')[0] not in clip_split}
    G_mg2 = {k: v for k, v in G_all.items() if int(np.diff(tk[k[0]]['frames'][k[1]:k[1]+8]).max()) <= 2}
    G_mg3 = {k: v for k, v in G_all.items() if int(np.diff(tk[k[0]]['frames'][k[1]:k[1]+8]).max()) <= 3}
    G_ng1 = {k: v for k, v in G_all.items() if int((np.diff(tk[k[0]]['frames'][k[1]:k[1]+8]) > 1).sum()) <= 1}
    PAD1 = PAD.get(1, {}); PAD2 = PAD.get(2, {})
    PAD12 = {**PAD1, **PAD2}
    PADall = {k: v for nm, d in PAD.items() for k, v in d.items()}
    M_center = dict(M_all)  # label handled separately
    # majority / center labels
    maj_lab = {}; cen_lab = {}; maj_ok = {5: {}, 6: {}, 7: {}}
    run2 = {}
    for (tid, s, _mt) in M_all:
        l = tk[tid]['labels'][s:s+8]
        cnt = collections.Counter(l)
        m = max(cnt.values()); ml = cnt.most_common(1)[0][0]
        mk = (tid, s, 'M')
        maj_lab[mk] = ml; cen_lab[mk] = l[4]
        for th in (5, 6, 7):
            if m >= th: maj_ok[th][mk] = ml
        if len([1 for i in range(1, 8) if l[i] != l[i-1]]) <= 1:
            run2[mk] = ml
    center_eq_maj = {k: v for k, v in cen_lab.items() if v == maj_lab[k]}

    cands = collections.OrderedDict()
    cands['C0_baseline_strict_stride4'] = base_lab
    cands['A1_strict_dense_allstart'] = S
    cands['A2_strict_dense_newphase_only'] = S_new
    cands['A3_strict_dense_newphase_existing97'] = S_new_existing
    cands['A4_strict_dense_newphase_newclips'] = S_new_newclips
    cands['G1_gap_obs_all'] = G_all
    cands['G2_gap_obs_maxgap_le2'] = G_mg2
    cands['G3_gap_obs_maxgap_le3'] = G_mg3
    cands['G4_gap_obs_single_gap'] = G_ng1
    cands['P1_gap_pad_missing1'] = PAD1
    cands['P2_gap_pad_missing12'] = PAD12
    cands['P3_gap_pad_all'] = PADall
    cands['M1_mixed_centerlabel'] = cen_lab
    cands['M2_mixed_majority_ge7'] = maj_ok[7]
    cands['M3_mixed_majority_ge6'] = maj_ok[6]
    cands['M4_mixed_majority_ge5'] = maj_ok[5]
    cands['M5_mixed_center_eq_majority'] = center_eq_maj
    cands['M6_mixed_two_run_boundary'] = run2

    cand_summary = collections.OrderedDict()
    for name, d in cands.items():
        cand_summary[name] = full_summary(d, name)

    # union packages (dedup by key; label conflicts impossible because disjoint by construction except subsets)
    def union(*ds):
        o = {}
        for d in ds:
            for k, v in d.items():
                if k in o and o[k] != v:
                    raise ValueError('label conflict')
                o[k] = v
        return o
    pkgs = collections.OrderedDict()
    pkgs['PKG_A_strict_dense'] = union(S)
    pkgs['PKG_AG2_strict_dense+gap_obs_mg2'] = union(S, G_mg2)
    pkgs['PKG_AP1_strict_dense+gap_pad_missing1'] = union(S, PAD1)
    pkgs['PKG_AP12_strict_dense+gap_pad_missing12'] = union(S, PAD12)
    pkgs['PKG_AP1M6_strict_dense+gap_pad1+mixed_maj6'] = union(S, PAD1, maj_ok[6])
    pkgs['PKG_AM6_strict_dense+mixed_maj6'] = union(S, maj_ok[6])
    for name, d in pkgs.items():
        cand_summary[name] = full_summary(d, name)

    # fold effects for existing 97 clips only: candidate windows whose clip is in each fold's val set
    fold_eff = {}
    for f in cv['folds']:
        fid = str(f['fold_id'])
        vc = set(f['val_clips']); tc = set(f['train_clips'])
        fe = {}
        for name in ['C0_baseline_strict_stride4', 'A1_strict_dense_allstart', 'G2_gap_obs_maxgap_le2', 'P1_gap_pad_missing1', 'M3_mixed_majority_ge6', 'M1_mixed_centerlabel']:
            d = cands[name]
            vl = [v for k, v in d.items() if k[0].split('#')[0] in vc]
            tl = [v for k, v in d.items() if k[0].split('#')[0] in tc]
            fe[name] = {'val_windows': len(vl), 'val_class_counts': binc(vl), 'val_clips': len(set(k[0].split('#')[0] for k in d if k[0].split('#')[0] in vc))}
        fold_eff[fid] = fe

    # loss accounting
    baseclips = set(clip_split)
    noc = [c for c in clips_all if c not in baseclips]
    cause = collections.Counter()
    noc_detail = []
    for c in noc:
        ts = byclip.get(c, [])
        Ls = [len(t['frames']) for t in ts]
        if not ts or max(Ls) < 8:
            k = 'short_track_only'
        else:
            hasst = any((t['track_id'], s) in S for t in ts for s in range(0, len(t['frames'])-7))
            hasgp = any((t['track_id'], s, 'G') in G_all for t in ts for s in range(0, len(t['frames'])-7))
            hasmx = any((t['track_id'], s, 'M') in M_all for t in ts for s in range(0, len(t['frames'])-7))
            hasmxg = any((t['track_id'], s, 'X') in MXG for t in ts for s in range(0, len(t['frames'])-7))
            if hasst: k = 'missed_by_stride_alignment'
            elif hasgp and not hasmx: k = 'gap_only'
            elif hasmx and not hasgp: k = 'mixed_only'
            elif hasgp and hasmx: k = 'gap_and_mixed'
            else: k = 'gap_and_mixed_same_window'
        cause[k] += 1
        noc_detail.append({'clip_id': c, 'raw_frames': len(raw[c]), 'n_tracks': len(ts), 'max_track_len': max(Ls) if Ls else 0, 'n_tracks_ge8': sum(1 for x in Ls if x >= 8), 'cause': k})

    # tracks: how many tracks have >=1 baseline window / any strict dense window
    trk_base = set(k[0] for k in base); trk_S = set(k[0] for k in S); trk_G = set(k[0] for k in G_all); trk_P1 = set(k[0] for k in PAD1)
    tracks_ge8 = [t for t in tracks if len(t['frames']) >= 8]
    loss = {
        'raw_clips': len(clips_all), 'raw_files_seen': sum(len(v) for v in raw.values()),
        'clips_with_baseline_windows': len(baseclips), 'clips_without_baseline_windows': len(noc),
        'no_window_causes': dict(cause), 'no_window_clip_detail': noc_detail,
        'tracks_total': len(tracks), 'tracks_lt8': sum(1 for t in tracks if len(t['frames']) < 8),
        'tracks_ge8': len(tracks_ge8),
        'tracks_with_baseline_window': len(trk_base), 'tracks_ge8_with_baseline_window': len(set(trk_base) & set(t['track_id'] for t in tracks_ge8)),
        'tracks_with_strict_dense_window': len(trk_S), 'tracks_with_gap_obs_window': len(trk_G), 'tracks_with_gap_pad1_window': len(trk_P1),
        'baseline_slice_attempts': len(base) + 1876 + 1354,
        'rejected_stride4_slices_gap': 1876, 'rejected_stride4_slices_mixed': 1354,
        'duplicate_or_other': None,
    }
    # frame coverage
    tot_frames = sum(len(t['frames']) for t in tracks)
    covb = set(); cova = set()
    for t in tracks:
        L = len(t['frames'])
        for s in range(0, L-7):
            if (t['track_id'], s) in base:
                for i in range(s, s+8): covb.add((t['track_id'], i))
            if (t['track_id'], s) in S:
                for i in range(s, s+8): cova.add((t['track_id'], i))
    loss['frame_level'] = {'track_frames_total': tot_frames, 'frames_in_baseline_windows': len(covb), 'baseline_frame_coverage': round(len(covb)/tot_frames, 4), 'frames_in_strict_dense_windows': len(cova), 'strict_dense_frame_coverage': round(len(cova)/tot_frames, 4), 'track_frames_in_L_ge8': int(sum(len(t['frames']) for t in tracks_ge8))}
    # baseline split info
    loss['baseline_split_windows'] = {sp: sum(1 for w in wins if w['split'] == sp) for sp in ['train', 'val', 'test']}
    loss['baseline_split_clips'] = {sp: len(set(w['clip_id'] for w in wins if w['split'] == sp)) for sp in ['train', 'val', 'test']}

    # gap distribution full
    gap_dist = collections.Counter()
    for tid, s, _gt in G_all:
        fr = tk[tid]['frames'][s:s+8]; d = np.diff(fr)
        gap_dist[(int((d > 1).sum()), int(d.max()))] += 1
    gap_distribution = [{'n_gaps': k[0], 'max_gap': k[1], 'windows': v} for k, v in sorted(gap_dist.items(), key=lambda kv: (-kv[1], kv[0]))]

    # padded distribution
    pad_dist = collections.Counter()
    for nm, d in PAD.items():
        pad_dist[nm] = len(d)
    pad_by_obs = {}
    for nm, d in PAD.items():
        pad_by_obs[str(7-nm)] = {'n_missing': nm, 'windows': len(d), 'clips': len(set(k[0].split('#')[0] for k in d)), 'new_clips_vs_baseline': sorted(set(k[0].split('#')[0] for k in d) - baseclips)}

    # mixed distributions
    mdist = collections.Counter()
    for (tid, s, _mt) in M_all:
        l = tk[tid]['labels'][s:s+8]; c = collections.Counter(l)
        mdist[(max(c.values()), len(c))] += 1

    # per-clip table
    rows = []
    for c in clips_all:
        ts = byclip.get(c, [])
        Ls = [len(t['frames']) for t in ts]
        brow = [w for w in wins if w['clip_id'] == c]
        def cnt(d): return sum(1 for k in d if k[0].split('#')[0] == c)
        rows.append({
            'clip_id': c, 'raw_frames': len(raw[c]), 'n_tracks': len(ts),
            'max_track_len': max(Ls) if Ls else 0, 'n_tracks_ge8': sum(1 for x in Ls if x >= 8),
            'baseline_windows': len(brow), 'baseline_split': clip_split.get(c, ''),
            'baseline_fold': clip_fold.get(c, ''),
            'strict_dense': cnt(S), 'strict_newphase': cnt(S_new),
            'gap_obs_all': cnt(G_all), 'gap_obs_mg2': cnt(G_mg2), 'gap_obs_mg3': cnt(G_mg3),
            'gap_pad_missing1': cnt(PAD1), 'gap_pad_missing12': cnt(PAD12),
            'mixed_any': cnt(M_all), 'mixed_maj6': cnt(maj_ok[6]), 'mixed_center': cnt(cen_lab),
            'mixed_center_eq_maj': cnt(center_eq_maj),
            'baseline_class_counts': '|'.join(str(x) for x in binc([w['label'] for w in brow])),
        })
    with (OUT/'clip_recovery_table.csv').open('w', encoding='utf-8-sig', newline='') as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wri.writeheader(); wri.writerows(rows)

    # top clips dominance for dense view
    per_clip_S = collections.Counter(k[0].split('#')[0] for k in S)
    top = per_clip_S.most_common(8)
    dominance = {'top_clips': top, 'top5_share': round(sum(v for _, v in top[:5])/len(S), 4), 'clip_window_count_quantiles': [int(x) for x in np.percentile(list(per_clip_S.values()), [0, 25, 50, 75, 100])]}

    out = {
        'schema': 'v2-data-recovery-stats-v1',
        'generated_by': 'research_v2/data_recovery/analyze_recovery.py',
        'inputs_readonly': {
            'track_inventory_v2': str(ROOT/'stgcn_work'/'track_inventory_v2.jsonl'),
            'windows_metadata': str(DATA/'windows_metadata.jsonl'),
            'cv_folds': str(CV),
            'raw_skeleton_filenames': str(ROOT/'rtmpose_skeleton'/'rtmpose_skeleton'),
        },
        'loss_accounting': loss,
        'candidate_summary': cand_summary,
        'fold_effects_existing97': fold_eff,
        'gap_obs_distribution': gap_distribution,
        'gap_pad_distribution': pad_by_obs,
        'mixed_distribution': [{'majority_count': k[0], 'n_labels': k[1], 'windows': v} for k, v in sorted(mdist.items())],
        'dense_dominance': dominance,
        'note': 'window counts only; candidate views not yet materialized by this script',
    }
    (OUT/'recovery_stats.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    # concise console matrix
    print('=== CANDIDATE MATRIX ===')
    for name, s in cand_summary.items():
        print(f"{name:46s} w={s['windows']:6d} clips={s['clips']:3d} newclips={s['n_new_clips_vs_baseline']:2d} ex97w={s['windows_in_baseline_97clips']:6d} cls={s['class_window_counts']}")
    print('=== LOSS ===')
    print(json.dumps({k: v for k, v in loss.items() if k != 'no_window_clip_detail'}, ensure_ascii=False, indent=1))
    print('=== FOLD EFFECTS ===')
    print(json.dumps(fold_eff, ensure_ascii=False)[:3000])
    print('=== PAD ==='); print(json.dumps(pad_by_obs, ensure_ascii=False))
    print('=== dominance ==='); print(dominance)


if __name__ == '__main__':
    main()