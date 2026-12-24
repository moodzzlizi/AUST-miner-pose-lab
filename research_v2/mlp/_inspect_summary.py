import json
from pathlib import Path
M=Path(r"D:\kuangshan\research_v2\mlp")
for cfg in ["baseline","alpha0.50","alpha0.75","alpha1.00"]:
    rc=json.load(open(M/"runs"/"seed42"/"fold0"/cfg/"run_config.json",encoding="utf-8"))
    n=rc["normalization"]
    print(cfg, "maxdiff", round(n["max_abs_diff_vs_original_xstd_ystd"],6), "equiv", n["equivalent_to_original"], "nvalid", n["n_train_valid_points"])
    if "sampler" in rc and "expected_draw_fraction" in rc["sampler"]: print("  draw frac", [round(x,4) for x in rc["sampler"]["expected_draw_fraction"]])
rc=json.load(open(M/"runs"/"seed42"/"fold0"/"baseline"/"run_config.json",encoding="utf-8"))
print("env", json.dumps(rc.get("environment"))[:800])
print("model_config", json.dumps(rc.get("model_config"))[:400])
print("optimizer", rc.get("optimizer"), "epochs", rc.get("epochs"), "bs", rc.get("batch_size"), "dropout", rc.get("dropout"), "device", rc.get("device"), "threads", rc.get("torch_num_threads"), "deterministic", rc.get("deterministic"))
print("val_used_for_selection", rc.get("val_used_for_selection"), "val_distribution_changed", rc.get("val_distribution_changed"), "old_test_used", rc.get("old_test_used"), "test_evaluated", rc.get("test_evaluated"))