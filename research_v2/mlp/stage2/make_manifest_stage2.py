#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Copy stage2 top-level deliverables, write stage2 manifest_sha256.json, and verify integrity."""
import hashlib, json, sys
from pathlib import Path

STAGE2 = Path(__file__).resolve().parent
MLP = STAGE2.parent
COPIES = ["RESULTS_stage2.md", "summary_stage2.json"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def excluded(p):
    rel = p.relative_to(STAGE2)
    parts = rel.parts
    if any(x in ("_smoke", "__pycache__") for x in parts):
        return True
    if len(parts) == 1 and p.name.startswith("_dump"):
        return True
    if p.suffix == ".pyc":
        return True
    if p.name == "manifest_sha256.json":
        return True
    return False


def main():
    # 1) byte-for-byte copies to the top-level delivery interface
    for name in COPIES:
        src = STAGE2 / name
        dst = MLP / name
        dst.write_bytes(src.read_bytes())
        assert dst.read_bytes() == src.read_bytes(), name

    # 2) stage1 manifest must stay intact
    sm = json.loads((MLP / "manifest_sha256.json").read_text(encoding="utf-8"))
    entries = sm.get("files", sm)
    bad = []
    n = 0
    for rel, rec in entries.items():
        if rel == "manifest_sha256.json":
            continue
        fp = MLP / rel
        if not fp.is_file():
            bad.append([rel, "missing"])
            continue
        n += 1
        if sha(fp) != rec.get("sha256"):
            bad.append([rel, "changed"])
    intact = len(bad) == 0

    # 3) top-level copies record (included in manifest)
    top = {
        "schema": "v2-mlp-stage2-top-level-copies-v1",
        "note": "Byte-for-byte copies of the stage2 originals for the delivery interface. Source of truth remains stage2/.",
        "copies": {
            name: {
                "source": "stage2/" + name,
                "sha256": sha(STAGE2 / name),
                "bytes": (STAGE2 / name).stat().st_size,
                "top_level_path": str(MLP / name),
                "identical_to_source": (MLP / name).read_bytes() == (STAGE2 / name).read_bytes(),
            }
            for name in COPIES
        },
        "stage1_manifest": {
            "manifest": str(MLP / "manifest_sha256.json"),
            "n_files_checked": n,
            "mismatches": bad,
            "intact": intact,
        },
    }
    assert intact, bad
    assert all(v["identical_to_source"] for v in top["copies"].values())
    (STAGE2 / "top_level_copies_sha256.json").write_text(
        json.dumps(top, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # 4) manifest of all stage2 deliverables
    man = {}
    for p in sorted(STAGE2.rglob("*")):
        if p.is_dir() or excluded(p):
            continue
        rel = str(p.relative_to(STAGE2)).replace("\\", "/")
        man[rel] = {"sha256": sha(p), "bytes": p.stat().st_size}
    out = {
        "schema": "v2-mlp-stage2-manifest-sha256-v1",
        "root": str(STAGE2),
        "n_files": len(man),
        "excludes": ["_smoke/**", "__pycache__/**", "stage2/_dump*.py", "*.pyc", "manifest_sha256.json (self)"],
        "top_level_copies_record": "top_level_copies_sha256.json",
        "stage1_manifest_intact": {"n_files_checked": n, "mismatches": bad, "intact": intact},
        "files": man,
    }
    (STAGE2 / "manifest_sha256.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # 5) verify the manifest itself (all listed hashes still match)
    mm = json.loads((STAGE2 / "manifest_sha256.json").read_text(encoding="utf-8"))
    mism = [rel for rel, rec in mm["files"].items() if sha(STAGE2 / rel) != rec["sha256"]]
    assert not mism, mism[:5]
    print(json.dumps({
        "n_stage2_files": len(man),
        "stage2_manifest_bytes": (STAGE2 / "manifest_sha256.json").stat().st_size,
        "top_level_copies": {k: {"sha256": v["sha256"], "bytes": v["bytes"]} for k, v in top["copies"].items()},
        "stage1_files_checked": n, "stage1_intact": intact,
        "manifest_recheck_mismatches": len(mism),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
