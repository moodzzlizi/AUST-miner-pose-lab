import json,os
base="D:/kuangshan/research_v2/mlp/stage2/"
for f in ["orchestrator_state.json","orchestrator_state_stageB.json"]:
 d=json.load(open(base+f))
 print("==",f, list(d.keys()))
 print(json.dumps({k:v for k,v in d.items() if k not in ("runs","results","jobs")}, ensure_ascii=False)[:2000])
S=json.load(open(base+"summary_stage2.json"))
print("runs n",len(S["runs"]), list(S["runs"][0].keys()))
print("sum elapsed", sum(r["elapsed_sec"] for r in S["runs"]))
print("one state run", str(json.load(open(base+"orchestrator_state.json")).get("runs",[])[:1])[:500])