import json,time,sys
import httpx
base='http://127.0.0.1:8765'
photo=r'D:\kuangshan\portable_build\MinerPoseLab_Portable_v2.0.0\demo_samples\photos\photo_01_0005075.jpg'
video=r'D:\kuangshan\portable_build\MinerPoseLab_Portable_v2.0.0\demo_samples\videos\video_01_p214_210-233.mp4'
for kind,path in [('image',photo),('video',video)]:
    t=time.time()
    with open(path,'rb') as f:
        r=httpx.post(base+'/api/v1/analyze/'+kind,files={'file':(path.split('\\')[-1],f,'application/octet-stream')},timeout=240)
    j=r.json(); dt=time.time()-t; print('envelope keys',list(j)); j=j.get('result',j)
    if kind=='image':
        p=j.get('photo',{}); ps=p.get('persons',[])
        print('IMAGE',r.status_code,'status=',j.get('status'),'persons=',len(ps),'time=',round(dt,2))
        print('  result status=',j.get('status'),'top1=',[(x.get('behavior',{}).get('name'),round(x.get('behavior',{}).get('probability',0),3)) for x in ps])
    else:
        v=j.get('video',{}); ws=v.get('window_predictions',[])
        print('VIDEO',r.status_code,'frames=',v.get('frame_count'),'wins=',len(ws),'time=',round(dt,2))
        print('  top1=',[(x.get('name'),round(x.get('probability',0),3)) for x in ws[:3]])
    print('  keys=',list(j)[:20])