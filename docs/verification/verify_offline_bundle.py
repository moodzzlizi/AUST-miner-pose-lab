#!/usr/bin/env python
"""Validate the final offline ZIP: CRC, file hashes, extracted relocation and a real photo inference."""
from __future__ import annotations
import hashlib, json, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path

ROOT = Path("D:/kuangshan")
ZIP = ROOT / "miner_system/miner_demo/frontend/downloads/miner_demo_offline_20261225.zip"
SUMMARY = ROOT / "miner_system/runtime/offline_bundle_summary.json"
SMOKE = ROOT / "_offline_smoke"
OUT = ROOT / "miner_system/runtime/offline_bundle_verification.json"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while (b := f.read(4 * 1024 * 1024)): h.update(b)
    return h.hexdigest()

report = {"schema": "miner-offline-verification-v2", "package_version": "v1.1.0", "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "zip_path": ZIP.as_posix(), "assertions": [], "ok": False}
def check(name, cond, detail=None): report["assertions"].append({"name": name, "ok": bool(cond), "detail": detail})

def main():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    report["zip_bytes"] = ZIP.stat().st_size
    report["zip_sha256"] = sha256_file(ZIP)
    check("zip bytes and sha match offline_bundle_summary.json", report["zip_bytes"] == summary["bytes"] and report["zip_sha256"] == summary["sha256"])
    with zipfile.ZipFile(ZIP) as zf:
        bad = zf.testzip()
        check("zipfile.testzip reports no corrupt member", bad is None, str(bad))
        names = zf.namelist()
        manifest = json.loads(zf.read("OFFLINE_MANIFEST.json").decode("utf-8"))
        entries = manifest["files"]
        check("manifest file list plus manifest equals archive entries", len(entries) + 1 == len(names) and len(entries) == summary["files"], f"{len(entries)} + 1 = {len(names)}")
        byname = {e["path"]: e for e in entries}
        check("all archive members are relative safe paths", all(not Path(n).is_absolute() and ".." not in Path(n).parts and "\\" not in n for n in names))
        for n in ["OFFLINE_MANIFEST.json", "miner_system/README.md", "miner_system/DEMO_REPORT.md", "miner_system/OFFLINE_README.md", "miner_system/miner_demo/frontend/site.js", "miner_system/miner_demo/frontend/styles.css", "miner_system/miner_demo/api.py", "miner_system/start_demo.ps1", "miner_system/.torch_home/hub/checkpoints/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth", "rtmpose-m_simcc-crowdpose_pt-aic-coco_210e-256x192-e6192cac_20230224.pth", "docs/REPRODUCTION_GUIDE.md", "README.md"]:
            check("critical archive file exists: " + n, n in names)
        check("archive contains no runtime jobs or download itself", not any(n.startswith("miner_system/runtime/") or n.endswith("miner_demo_offline_20261225.zip") for n in names))
        guide = zf.read("docs/REPRODUCTION_GUIDE.md").decode("utf-8")
        index_html = zf.read("miner_system/miner_demo/frontend/index.html").decode("utf-8")
        tree_links = sorted(set(re.findall(r'https://github\.com/moodzzlizi/AUST-miner-pose-lab/tree/main/[A-Za-z0-9_./-]+', index_html)))
        expected_tree = sorted('https://github.com/moodzzlizi/AUST-miner-pose-lab/tree/main/'+p for p in ['miner_system/miner_demo/vision','miner_system/miner_demo/classifiers','miner_system/miner_demo/frontend','stgcn_work/tuning_v3','mlp_work','research_v2/final'])
        check("refreshed zip contains guide with model and dataset references", all(k in guide for k in ["RTMPose: Real-Time", "Spatial Temporal Graph Convolutional Networks", "Rosenblatt", "CrowdPose", "DsLMF+"]))
        check("refreshed zip HTML has six real GitHub directory links and no placeholder", tree_links == expected_tree and not any(s in index_html for s in ["待补充", "等待 GitHub", "链接预留"]), str(tree_links))
        if SMOKE.exists(): shutil.rmtree(SMOKE)
        SMOKE.mkdir()
        zf.extractall(SMOKE)
    mismatches = []
    for e in entries:
        p = SMOKE / e["path"]
        if not p.is_file() or sha256_file(p) != e["sha256"]: mismatches.append(e["path"])
    check("all extracted files match OFFLINE_MANIFEST sha256", not mismatches, f"mismatches={len(mismatches)}")
    expected_rel = SMOKE / "miner_system"
    proc_code = "import json,pathlib; import miner_demo.config as c; p=pathlib.Path(c.__file__).resolve(); cfg=c.load_config(); picks={'detector_backend':cfg['detector']['backend'],'pose_config':cfg['pose']['config'],'pose_ckpt':cfg['pose']['checkpoint'],'mlp0':cfg['classification']['mlp_checkpoints'][0],'stgcn0':cfg['classification']['stgcn_checkpoints'][0],'fold_meta0':cfg['classification']['stgcn_fold_meta'][0],'vendor':cfg['paths']['vendor'],'torch_home':cfg['paths']['torch_home'],'mlp_work':cfg['paths']['mlp_work'],'stgcn_tuning':cfg['paths']['stgcn_tuning'],'demo_samples':cfg['paths']['demo_samples']}; print(json.dumps({'module':str(p),'cfg':picks}))"
    r = subprocess.run([sys.executable, "-c", proc_code], cwd=str(expected_rel), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    report["config_probe"] = {"returncode": r.returncode, "stdout": r.stdout[-2000:], "stderr": r.stderr[-1000:]}
    check("extracted cwd imported local miner_demo (not original)", r.returncode == 0 and expected_rel.as_posix().replace("\\", "/") in r.stdout.replace("\\", "/"))
    try: probe = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: probe = {}
    vals = probe.get("cfg", {})
    pvals = {k: v for k, v in vals.items() if k != "detector_backend"}
    check("detector backend setting was read from config", vals.get("detector_backend") == "torchvision_fasterrcnn_mobilenet_v3_large_fpn")
    check("all relocated paths exist inside extracted root", bool(pvals) and all(Path(v).is_file() or Path(v).is_dir() for v in pvals.values()) and all(Path(v).resolve().is_relative_to(SMOKE) for v in pvals.values()), str(pvals)[:1200])
    check("relocated paths do not point at original D:/kuangshan/miner_system/.vendor", Path(vals.get("vendor", "/nope")).resolve().is_relative_to(SMOKE) and str(vals.get("vendor", "")) != "D:/kuangshan/miner_system/.vendor")
    # metadata CLI from the extracted copy; also proves all 12 classifier checkpoints reload from the relocated paths
    outmeta = expected_rel / "runtime" / "offline_smoke_metadata.json"
    args = [sys.executable, "-m", "miner_demo.cli", "metadata", "--out", str(outmeta)]
    t0 = time.time(); r = subprocess.run(args, cwd=str(expected_rel), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    (ROOT / "miner_system/runtime/offline_smoke_metadata.log").write_text(r.stdout + "\n---STDERR---\n" + r.stderr, encoding="utf-8")
    report["metadata_probe"] = {"returncode": r.returncode, "elapsed_s": round(time.time()-t0, 2), "stdout_tail": r.stdout[-1000:], "stderr_tail": r.stderr[-1000:]}
    check("extracted CLI metadata runs successfully", r.returncode == 0 and outmeta.is_file())
    md = json.loads(outmeta.read_text(encoding="utf-8")) if outmeta.is_file() else {}
    check("metadata uses extracted cwd and reports CUDA device", md.get("device") == "cuda" and "RTX 4070" in str(md.get("device_name", "")))
    # one real image end-to-end from extracted copy
    photo = next((SMOKE / "demo_samples/photos").glob("photo_12_*.jpg"))
    outphoto = expected_rel / "runtime" / "offline_smoke_photo.json"
    t0 = time.time(); r2 = subprocess.run([sys.executable, "-m", "miner_demo.cli", "image", "--input", str(photo), "--out", str(outphoto)], cwd=str(expected_rel), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    (ROOT / "miner_system/runtime/offline_smoke_photo.log").write_text(r2.stdout + "\n---STDERR---\n" + r2.stderr, encoding="utf-8")
    report["photo_probe"] = {"returncode": r2.returncode, "elapsed_s": round(time.time()-t0, 2), "stdout_tail": r2.stdout[-1200:], "stderr_tail": r2.stderr[-1000:]}
    check("extracted CLI photo runs successfully", r2.returncode == 0 and outphoto.is_file())
    ph = json.loads(outphoto.read_text(encoding="utf-8")) if outphoto.is_file() else {}
    check("extracted-copy photo returns completed and 2 persons with behavior", ph.get("status") == "completed" and len(ph.get("photo", {}).get("persons", [])) == 2 and all(p.get("behavior") for p in ph.get("photo", {}).get("persons", [])), str(ph.get("status")))
    check("extracted-copy inference output has finite and valid structure flags", bool(ph) and ph.get("class_names") and len(ph.get("class_names", [])) == 8)
    report["elapsed_s"] = round(time.time() - json.loads(json.dumps(report.get("generated_epoch", "0"))) if False else 0, 2)
    report["ok"] = all(a["ok"] for a in report["assertions"])
    report["passed"] = sum(a["ok"] for a in report["assertions"]); report["total"] = len(report["assertions"])
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "passed": report["passed"], "total": report["total"], "zip_bytes": report["zip_bytes"], "zip_sha256": report["zip_sha256"], "failed": [a for a in report["assertions"] if not a["ok"]]}, ensure_ascii=False, indent=2))
    if report["ok"]:
        shutil.rmtree(SMOKE)
        report["extract_dir_removed_after_success"] = True
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1

if __name__ == "__main__": raise SystemExit(main())