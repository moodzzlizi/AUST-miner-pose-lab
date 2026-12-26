import hashlib, os, sys, time, zipfile
from pathlib import Path

stage = Path(r"D:\kuangshan\portable_build\MinerPoseLab_Portable_v2.0.0")
out = Path(r"D:\kuangshan\portable_build\MinerPoseLab_Portable_v2.0.0_Windows_x64.zip")
assert stage.is_dir() and stage.name == "MinerPoseLab_Portable_v2.0.0"
t0 = time.time()
STORE_EXT = {".zip", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".mp4", ".7z"}
n_files = 0; n_dirs = 0; total = 0; deflated = 0; stored = 0
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
    root_arc = stage.name + "/"
    zi = zipfile.ZipInfo(root_arc, time.localtime()[:6]); zi.external_attr = 0o40755 << 16; zf.writestr(zi, b"")
    for dp, dn, fn in os.walk(stage):
        dn.sort(); fn.sort()
        d = Path(dp)
        if d != stage:
            rel = d.relative_to(stage.parent).as_posix() + "/"
            zi = zipfile.ZipInfo(rel, time.localtime(d.stat().st_mtime)[:6]); zi.external_attr = 0o40755 << 16; zf.writestr(zi, b"")
            n_dirs += 1
        for f in fn:
            p = d / f
            arc = p.relative_to(stage.parent).as_posix()
            comp = zipfile.ZIP_STORED if p.suffix.lower() in STORE_EXT else zipfile.ZIP_DEFLATED
            zf.write(p, arc, compress_type=comp)
            n_files += 1; total += p.stat().st_size
            if comp == zipfile.ZIP_STORED: stored += 1
            else: deflated += 1
            if n_files % 1000 == 0:
                print(f"progress files={n_files} dirs={n_dirs} bytes={total} elapsed={time.time()-t0:.1f}s", flush=True)
print(f"wrote {out} bytes={out.stat().st_size} files={n_files} dirs={n_dirs} source_bytes={total} stored={stored} deflated={deflated} elapsed={time.time()-t0:.1f}s", flush=True)
h = hashlib.sha256();
with open(out, "rb") as f:
    while True:
        b = f.read(8*1024*1024)
        if not b: break
        h.update(b)
shex = h.hexdigest(); print("SHA256", shex, flush=True)
(out.with_suffix(out.suffix + ".sha256")).write_text(shex + "  " + out.name + "\n", encoding="utf-8")
with zipfile.ZipFile(out, "r", allowZip64=True) as zf:
    names = zf.namelist()
    print("namelist", len(names), "topdirs", sorted(set(n.split("/")[0] for n in names))[:10], flush=True)
    bad = zf.testzip()
    print("testzip_bad", bad, flush=True)
    if bad: raise SystemExit(3)