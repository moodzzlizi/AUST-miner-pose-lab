import json
from pathlib import Path
st=Path(r"D:\kuangshan\research_v2\mlp\stage2"); S=json.load(open(st/"summary_stage2.json"))
print("protocol", json.dumps(S["protocol"],indent=1)[:800])
print("prereg", json.dumps(S["preregistration"],indent=1)[:800])
print("baseline_meta", json.dumps(S["baseline_meta"],indent=1)[:800])
print("candidates keys", list(S["candidates"].keys()))
print("candidate a035", json.dumps(S["candidates"]["alpha0.35"],indent=1)[:900])
print("pooled keys", list(S["oof"]["42"]["alpha0.35"]["pooled"].keys()))
print("cm shape", len(S["oof"]["42"]["alpha0.35"]["pooled"].get("confusion_matrix",[])))
print("runs n", len(S["runs"]), "runs sample keys", list(S["runs"][0].keys()))