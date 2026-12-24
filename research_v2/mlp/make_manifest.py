#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Write manifest_sha256.json for the v2-mlp deliverables + final artifact sanity."""
import json, hashlib
from pathlib import Path
M = Path(__file__).resolve().parent
files = []
for p in sorted(M.rglob("*")):
    if p.is_dir() or "_smoke" in p.parts: continue
    if p.suffix in (".pyc",) or p.name == "manifest_sha256.json": continue
    files.append(p)
man = {}
for p in files:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    man[str(p.relative_to(M)).replace("\\", "/")] = {"sha256": h, "bytes": p.stat().st_size}
out = {"schema": "v2-mlp-manifest-sha256-v1", "root": str(M), "n_files": len(man), "excludes": ["_smoke/**", "*.pyc"], "files": man}
(M/"manifest_sha256.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
# checks
run_dirs = list((M/"runs"/"seed42").glob("fold*/*"))
print("run dirs", len(run_dirs), "all 6 files:", all(len(list(d.iterdir()))==6 for d in run_dirs))
logs = list((M/"logs").glob("*.log")); print("logs", len(logs))
print("manifest files", len(man))
for k in ["RESULTS.md","summary.json","validation_seed42.json","norm_crosscheck_vs_protocol.json"]: print(k, man[k]["bytes"], man[k]["sha256"][:16])
print("manifest bytes", (M/"manifest_sha256.json").stat().st_size)