import json
P=json.load(open("D:/kuangshan/research_v2/mlp/stage2/stage2_spec.json"))
print(json.dumps(P["initial_hashes"],ensure_ascii=False)[:1500])
print(json.dumps(P["gate"],ensure_ascii=False)[:1000])
print(json.dumps(P["seed_policy"],ensure_ascii=False)[:1000])
print("fixed_recipe", json.dumps(P["fixed_recipe"],ensure_ascii=False)[:1500])
print("protocol", json.dumps(P["protocol"],ensure_ascii=False)[:500])
print("baseline_ref", json.dumps(P["baseline_reference"],ensure_ascii=False)[:500])
print("purpose", P["purpose"][:500])