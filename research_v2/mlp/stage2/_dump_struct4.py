import json
S=json.load(open(r"D:\kuangshan\research_v2\mlp\stage2\summary_stage2.json"))
for cfg in S["gates"]["42"]:
    print(cfg, list(S["gates"]["42"][cfg]["criteria"].items()))
print("ps 43 criteria", S["gates"]["43"]["alpha0.35"]["criteria"])
print("G agg keys", S["gates"]["42"]["alpha0.35"].keys())
print("G per_seed 42 keys", list(json.load(open(r"D:\kuangshan\research_v2\mlp\stage2\three_seed_gate_report.json"))["candidates"]["alpha0.35"]["per_seed"]["42"]["criteria"].items()))