import zipfile, os, shutil, time
from pathlib import Path
z=Path(r"D:\kuangshan\portable_build\MinerPoseLab_Portable_v2.0.0_Windows_x64.zip")
out=Path(r"D:\kuangshan\portable_verify\解压 测试目录")
if out.exists(): raise SystemExit("refuse to overwrite existing extraction: "+str(out))
out.mkdir(parents=True)
print("extracting", z, z.stat().st_size, "to", out, flush=True)
t=time.time()
with zipfile.ZipFile(z) as f: f.extractall(out)
top=out/"MinerPoseLab_Portable_v2.0.0"
fc=dc=bs=0
for dp,dn,fn in os.walk(top):
    dc+=len(dn)
    for f in fn: fc+=1; bs+=os.path.getsize(os.path.join(dp,f))
print("extracted files",fc,"dirs",dc,"bytes",bs,"seconds",round(time.time()-t,1), flush=True)
print("exe_exists",(top/"启动软件.exe").exists(),"jobs_exists",(top/"miner_system"/"runtime"/"jobs"/"_uploads").exists(), flush=True)