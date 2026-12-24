import json
s=json.load(open(r"D:\kuangshan\research_v2\mlp\stage2\summary_stage2.json"))
for cfg in ["baseline","alpha0.35"]:
    cm=s["oof"]["42"][cfg]["pooled"]["confusion_matrix"]
    print("---",cfg)
    for row in cm: print(" ".join("%5d"%x for x in row))