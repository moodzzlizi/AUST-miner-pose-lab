r"""Select 20 photos + 20 24-frame clips from the raw DsLMF subset for demo acceptance.
Source data is never modified. Output: D:\kuangshan\demo_samples.
"""
from __future__ import annotations
import csv, hashlib, json, math, random, re, shutil, sys, time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image
import imageio_ffmpeg

sys.path.insert(0, r'D:\kuangshan\miner_system\.vendor')
import cv2

ROOT = Path(r'D:\kuangshan\miner_behavior _data2023_yolo')
RAW = ROOT / 'images'
LAB = ROOT / 'labels'
OUT = Path(r'D:\kuangshan\demo_samples')
EXCLUDE = {'p61-593', 'p68-38', 'p68-66', 'p70-11', 'p61-1292'}
CLASSES = ['walking','sitting','standing','operation','stoop','lean_against','tumble','climb_over']
CLASS_CN = {'walking':'行走','sitting':'坐姿','standing':'站立','operation':'操作','stoop':'俯身','lean_against':'倚靠','tumble':'摔倒','climb_over':'攀爬'}
QUOTAS = [2, 3, 7, 1, 2, 2, 2, 1]  # walk,sit,stand,op,stoop,lean,tumble,climb = 20
VIDEO_SEED = 20261225
PHOTO_SEED = 20261226
CONTEXT = 4  # two-frame context on each side not needed; video is exactly 24 source frames

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def parse_name(stem: str):
    m = re.fullmatch(r'(p\d+|zt\d+)-(\d+)', stem)
    if m:
        return m.group(1), int(m.group(2))
    if re.fullmatch(r'\d+', stem):
        return 'numeric', int(stem)
    raise ValueError('unexpected image name: ' + stem)

def read_labels(sp: str, stem: str):
    p = LAB / sp / (stem + '.txt')
    out = []
    try:
        for ln in p.read_text(encoding='utf-8').splitlines():
            a = ln.split()
            if len(a) != 5:
                continue
            c = int(float(a[0]))
            if 0 <= c < 8 and all(math.isfinite(float(x)) for x in a[1:]):
                out.append(c)
    except (UnicodeDecodeError, OSError):
        return []
    return out

def runs_of(ids):
    ids = sorted(ids)
    if not ids: return []
    out=[]; a=b=ids[0]
    for v in ids[1:]:
        if v == b + 1: b = v
        else: out.append((a,b)); a=b=v
    out.append((a,b)); return out

def resize_rgb(im: Image.Image, max_side=960):
    w,h = im.size
    s = min(1.0, max_side / max(w,h))
    nw, nh = int(round(w*s)), int(round(h*s))
    nw += nw % 2; nh += nh % 2  # H.264 yuv420p needs even dims
    nw = min(nw, w if w % 2 == 0 else w-1); nh=min(nh, h if h % 2 == 0 else h-1)
    if (nw, nh) != (w,h): im = im.resize((nw,nh), Image.Resampling.LANCZOS)
    return im

def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit('Refusing to overwrite non-empty ' + str(OUT))
    (OUT/'videos').mkdir(parents=True, exist_ok=True)
    (OUT/'photos').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    images = []
    for sp in ('train','val'):
        for p in sorted((RAW/sp).glob('*.jpg')):
            if p.stem in EXCLUDE: continue
            clip, fid = parse_name(p.stem)
            images.append({'stem':p.stem,'split':sp,'path':p,'clip':clip,'frame':fid})
    assert len(images) == 24704, len(images)
    by_clip = defaultdict(dict); labels_by_img = {}
    for r in images:
        assert r['frame'] not in by_clip[r['clip']], (r['clip'], r['frame'])
        by_clip[r['clip']][r['frame']] = r
        labels_by_img[r['stem']] = read_labels(r['split'], r['stem'])
    # Every 24-frame contiguous source slice, classified only by source YOLO label counts.
    slices=[]
    for clip, frames in by_clip.items():
        fids=sorted(frames)
        for a,b in runs_of(fids):
            for st in range(a, b-24+2):
                f=tuple(range(st,st+24))
                if all(x in frames for x in f):
                    cnt = Counter()
                    for x in f: cnt.update(labels_by_img[frames[x]['stem']])
                    dom = max(range(8), key=lambda c:(cnt[c], -c))
                    slices.append({'clip':clip,'start':st,'end':st+23,'frame_ids':list(f),'counts':[cnt[i] for i in range(8)],'dom':dom})
    assert len(slices) == 4482, len(slices)
    groups=defaultdict(list)
    for s in slices: groups[s['dom']].append(s)
    rng=random.Random(VIDEO_SEED)
    for g in groups.values(): rng.shuffle(g)
    # Pick scarce classes first; enforce one selected video per source clip globally.
    order=sorted(range(8), key=lambda c: len({s['clip'] for s in groups[c]}))
    chosen=[]; used=set(); picked=Counter()
    for c in order:
        while picked[c] < QUOTAS[c]:
            added = False
            for s in groups[c]:
                if s['clip'] in used: continue
                us=set(used); us.add(s['clip'])
                # look-ahead: remaining quotas must still fit in unused clips
                ok=True
                for cc in range(8):
                    if cc==c or picked[cc]>=QUOTAS[cc]: continue
                    avail=len({x['clip'] for x in groups[cc] if x['clip'] not in us})
                    if avail < QUOTAS[cc]-picked[cc]: ok=False; break
                if not ok: continue
                chosen.append(s); picked[c]+=1; used.add(s['clip']); added=True; break
            if not added: break
    assert len(chosen)==20 and all(picked[c]==QUOTAS[c] for c in range(8)), (len(chosen),picked)
    chosen.sort(key=lambda s:(s['dom'], s['clip'], s['start']))
    video_entries=[]
    for idx,s in enumerate(chosen,1):
        clip=s['clip']; frames=s['frame_ids']; frs=[by_clip[clip][x] for x in frames]
        # sanity: all 24 frames are truly consecutive numerical ids in the source clip
        assert all(frames[i+1]==frames[i]+1 for i in range(23))
        sizes=[]; rgb=[]
        for r in frs:
            with Image.open(r['path']) as im:
                im=im.convert('RGB'); sizes.append(im.size); rgb.append(np.asarray(resize_rgb(im,960)))
        assert len(set(sizes))==1, (clip,set(sizes))
        h,w=rgb[0].shape[:2]; assert all(a.shape[:2]==(h,w) for a in rgb)
        name=f"video_{idx:02d}_{clip}_{frames[0]}-{frames[-1]}.mp4"
        op=OUT/'videos'/name
        gen=imageio_ffmpeg.write_frames(str(op),(w,h),pix_fmt_in='rgb24',pix_fmt_out='yuv420p',fps=8,codec='libx264',quality=5,macro_block_size=2)
        try:
            next(gen)
            for arr in rgb: gen.send(np.ascontiguousarray(arr))
        finally:
            gen.close()
        # verify using OpenCV: exactly 24 frames and nonzero size
        cap=cv2.VideoCapture(str(op)); got=0
        while True:
            ok,fr=cap.read()
            if not ok: break
            got+=1
        cap.release()
        assert got==24, (name,got)
        assert op.stat().st_size>1000
        video_entries.append({
            'id':f'video_{idx:02d}','file':'videos/'+name,'source_clip':clip,
            'frame_start':frames[0],'frame_end':frames[-1],'frame_ids':frames,'frame_count':24,
            'dominant_class_id':s['dom'],'dominant_class_name':CLASSES[s['dom']],'dominant_class_cn':CLASS_CN[CLASSES[s['dom']]],
            'source_label_counts':{CLASSES[i]:s['counts'][i] for i in range(8)},
            'source_splits':sorted({r['split'] for r in frs}),'source_files':[r['split']+'/images/'+r['stem']+'.jpg' for r in frs],
            'source_resolution':list(sizes[0]),'encoded_resolution':[w,h],'encoded_fps':8,
            'output_sha256':sha256_file(op),'output_bytes':op.stat().st_size})
    # 20 random photos from 20 distinct clips not already used by videos.
    cand=[r for r in images if r['clip'] not in used]
    cf=defaultdict(list)
    for r in cand: cf[r['clip']].append(r)
    cclips=sorted(cf)
    rng2=random.Random(PHOTO_SEED)
    photo_clips=rng2.sample(cclips,20)
    photo_rows=sorted(photo_clips)
    photo_entries=[]
    for idx,clip in enumerate(photo_rows,1):
        r=rng2.choice(cf[clip])
        op=OUT/'photos'/f"photo_{idx:02d}_{r['clip']}_{r['frame']}.jpg"
        shutil.copy2(r['path'],op)
        with Image.open(op) as im: w,h=im.size
        cc=Counter(labels_by_img[r['stem']])
        dom=max(range(8), key=lambda c:(cc[c],-c)) if cc else None
        photo_entries.append({'id':f'photo_{idx:02d}','file':'photos/'+op.name,'source_clip':clip,'frame_id':r['frame'],
            'source_split':r['split'],'source_file':r['split']+'/images/'+r['stem']+'.jpg',
            'source_label_counts':{CLASSES[i]:cc[i] for i in range(8) if cc[i]}, 'dominant_class_id':dom,
            'dominant_class_name':CLASSES[dom] if dom is not None else None, 'resolution':[w,h],
            'output_sha256':sha256_file(op),'output_bytes':op.stat().st_size, 'copied_byte_identical':sha256_file(op)==sha256_file(r['path'])})
    assert len(photo_entries)==20 and len({p['source_clip'] for p in photo_entries})==20
    # Collision check with source values: no source mutation performed.
    generated=datetime.now(timezone.utc).isoformat()
    manifest={'version':'demo-samples-v1','generated_utc':generated,
        'purpose':'20 visible acceptance inputs from the raw DsLMF miner_behavior subset; no skeleton JSON used as input',
        'source_root':str(ROOT),'excluded_source_stems':sorted(EXCLUDE),'random_seeds':{'video':VIDEO_SEED,'photo':PHOTO_SEED},
        'video_selection':'stratified random over every 24-frame contiguous source slice by dominant source-YOLO-label count; quotas '+str(QUOTAS)+'; one video per clip; no model outputs used',
        'photo_selection':'random clips without video clips; one random frame per clip',
        'notes':['Source timestamps/FPS are not present; 8 fps is only the replay/encoding timebase and gives 3 s for 24 frames.',
                 'The source labels are only for selecting/tracing inputs, not an accuracy metric or retrained split.',
                 'These source clips are inside the DsLMF research data used for training/tuning; demo only, not independent test.',
                 'Images/videos here are copies/re-encodes; originals were not modified.'],
        'counts':{'videos':len(video_entries),'photos':len(photo_entries)}, 'videos':video_entries,'photos':photo_entries}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    with open(OUT/'manifest.csv','w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f); wr.writerow(['kind','id','file','source_clip','frame_start','frame_end','dominant_class_id','dominant_class','splits','resolution','sha256','bytes'])
        for x in video_entries: wr.writerow(['video',x['id'],x['file'],x['source_clip'],x['frame_start'],x['frame_end'],x['dominant_class_id'],x['dominant_class_name'],'|'.join(x['source_splits']),f"{x['encoded_resolution'][0]}x{x['encoded_resolution'][1]}",x['output_sha256'],x['output_bytes']])
        for x in photo_entries: wr.writerow(['photo',x['id'],x['file'],x['source_clip'],x['frame_id'],x['frame_id'],'' if x['dominant_class_id'] is None else x['dominant_class_id'],x['dominant_class_name'] or '',x['source_split'],f"{x['resolution'][0]}x{x['resolution'][1]}",x['output_sha256'],x['output_bytes']])
    # README for human acceptance (short).
    lines=['# 演示样本（20 张照片 + 20 段视频）','', '来源：DsLMF miner_behavior 子集的原始图像（未使用骨架 JSON 作为输入）。原数据只读；本目录是独立拷贝/转码。', '',
        '- 视频：24 个连续原始帧号，T=8、步长4 可产生 5 个窗口；8 fps 只是回放/编码时间基（源数据无原始 FPS/时间戳）。',
        '- 视频按源标注中24帧的全部框类别计数得到主导类，按配额 '+str(QUOTAS)+' 做分层随机抽取；同一 clip 最多1段；抽取完全在推理前完成。',
        '- 照片：在视频未用的 clip 中随机抽 20 个不同 clip，每 clip 随机 1 帧；文件字节与原图一致。',
        '- manifest.json 保存完整来源、帧号、标签计数、分辨率和 SHA256；manifest.csv 便于浏览。',
        '- 这些片段在 DsLMF 研究数据内，可能参与过训练/调参或模型选择；只用于验收演示，不可当作独立测试指标。', '',
        '## 视频清单', '', '| ID | 主导类 | clip：帧号 | 源标签计数(8类) | 编码分辨率 |', '|---|---|---|---|---|']
    for x in video_entries:
        cc=' / '.join(f'{CLASSES[i]}={x["source_label_counts"][CLASSES[i]]}' for i in range(8))
        lines.append(f"| {x['id']} | {x['dominant_class_name']}（{x['dominant_class_cn']}） | {x['source_clip']}: {x['frame_start']}–{x['frame_end']} | {cc} | {x['encoded_resolution'][0]}×{x['encoded_resolution'][1]} |")
    lines+=['','## 照片清单','', '| ID | clip：帧号 | 源标签计数 | 分辨率 |','|---|---|---|---|']
    for x in photo_entries:
        cc=' / '.join(f'{k}={v}' for k,v in x['source_label_counts'].items()) or '无有效框'
        lines.append(f"| {x['id']} | {x['source_clip']}: {x['frame_id']} | {cc} | {x['resolution'][0]}×{x['resolution'][1]} |")
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary={'videos':len(video_entries),'photos':len(photo_entries),'video_dominant_counts':dict(Counter(x['dominant_class_name'] for x in video_entries)),
             'video_clips_unique':len({x['source_clip'] for x in video_entries}),'photo_clips_unique':len(photo_entries),
             'photo_dominant_counts':dict(Counter(x['dominant_class_name'] or 'none' for x in photo_entries)),
             'elapsed_s':round(time.time()-t0,2),'manifest_sha256':sha256_file(OUT/'manifest.json')}
    (OUT/'_selection_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == '__main__': main()