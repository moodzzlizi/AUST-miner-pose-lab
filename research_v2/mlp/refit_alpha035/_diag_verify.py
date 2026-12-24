import json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refit_alpha035 as R
from model_mlp import load_checkpoint, model_from_checkpoint
from train_mlp import evaluate_model

data = R.ROOT / "data" / "mlp_dslmf_v1"
meta = json.loads((data / "dataset_meta.json").read_text(encoding="utf-8"))
X = np.load(data / "features.npy", allow_pickle=False)
y = np.load(data / "labels.npy", allow_pickle=False).astype(np.int64)
X_new, norm = R.build_full_refit_features(X, y, meta)
m = model_from_checkpoint(load_checkpoint(HERE / "seed42" / "final_model.pth", map_location="cpu"), strict=True).to("cuda")
m.eval()
print("EVAL_BATCH_SIZE", getattr(R.legacy, "EVAL_BATCH_SIZE", None))
met, pred = evaluate_model(m, X_new, y, R.CLASS_NAMES, "cuda", want_predictions=True)
probs = pred["probs"].astype(np.float64)
for bs in (256, 4096, 512, 128, 28284):
    parts=[]
    with torch.no_grad():
        for s in range(0, len(X_new), bs):
            xb = torch.from_numpy(np.ascontiguousarray(X_new[s:s+bs])).to("cuda")
            parts.append(m.forward_logits(xb).float().cpu().numpy())
    lg=np.concatenate(parts,0).astype(np.float64)
    mx=lg.max(axis=1,keepdims=True)
    p=np.exp(lg-mx); p/=p.sum(axis=1,keepdims=True)
    d=np.abs(p-probs)
    i=np.unravel_index(np.argmax(d), d.shape)
    print("bs",bs,"maxdiff",float(d.max()),"at",i,"prob",probs[i],"plog",p[i],"argmax equal",bool((p.argmax(1)==probs.argmax(1)).all()))
print("metric", met["accuracy"], met["macro_f1"], met["loss"])
