#!/usr/bin/env python
"""MLP smoke tests（不正式训练）。

覆盖：
  * M0 / M1 及消融配置的参数量、输出形状 (8,8)、softmax 契约；
  * synthetic 前向/反向：logits/probs/梯度全部有限；
  * M1：masked softmax 只作用于有效关节；无效关节输入被忽略；
    attention logit = 线性 score + log(conf+eps)（无偏置版作消融）；
    全无效 mask 样本前向/反向不 NaN，注意力全 0；
  * checkpoint save → load → 前向一致；
  * 相同 seed 下初始化/训练 step 可复现；
  * 若真实 data/mlp_dslmf_v1 已生成：读 train split 取一个 batch，前向 + 1 个优化步
    （不做多 epoch、不评估 val/test；不修改数据目录）；
  * GPU 小基准：params、batch=256 推理/训练步时延、显存峰值（仅在 CUDA 可用时）；
  * 可选 --e2e：在 smoke/e2e/ 里造合成数据，用真正的 train_mlp.py CLI 跑 2 个 epoch
    （M0/M1）并验证 eval --split val / test（合成数据）与确定性。

用法：
  python smoke_mlp.py                      # synthetic + GPU(若可用) + 真实数据(若存在)
  python smoke_mlp.py --e2e                # 上面全部 + CLI 端到端合成数据测试
  python smoke_mlp.py --device cpu --skip-gpu
  python smoke_mlp.py --skip-real --e2e

报告写到 <out-dir>/smoke_report.json（默认 mlp_work/smoke/），退出码 0=全部通过，1=有失败。
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    import model_mlp as M
    import train_mlp as T
except ImportError:  # pragma: no cover - packaged import
    from . import model_mlp as M
    from . import train_mlp as T

CLASS_NAMES = [
    "walking", "sitting", "standing", "operation",
    "stoop", "lean_against", "tumble", "climb_over",
]
REPORT_NAME = "smoke_report.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _record(checks: list[dict[str, Any]], name: str, fn: Callable[[], Any]) -> None:
    """运行一个检查函数：返回 dict 即通过；抛异常即失败并记录 traceback。"""
    t0 = time.perf_counter()
    try:
        detail = fn()
        if detail is None:
            detail = {}
        if not isinstance(detail, dict):
            detail = {"value": detail}
        checks.append({
            "name": name, "passed": True,
            "seconds": round(time.perf_counter() - t0, 3),
            "detail": _json_safe(detail),
        })
        print(f"[PASS] {name}  ({time.perf_counter() - t0:.2f}s)", flush=True)
    except Exception as exc:  # noqa: BLE001 - smoke runner records every failure
        checks.append({
            "name": name, "passed": False,
            "seconds": round(time.perf_counter() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)


# ===========================================================================
# synthetic features in the same layout as the real dataset
# ===========================================================================
def synthetic_features(batch: int = 8, seed: int = 0, all_invalid: bool = False) -> torch.Tensor:
    """float32 (batch, 56)。通道 [x_std, y_std, confidence, valid_mask]；行 0 全无效，行 1 部分无效。"""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(int(batch), M.FEATURE_DIM, generator=g)
    conf = torch.rand(int(batch), M.NUM_JOINTS, generator=g)
    mask = torch.ones(int(batch), M.NUM_JOINTS)
    if batch > 0:
        mask[:, 10:] = 0.0  # joints 10..13 always invalid in synthetic data
    if batch > 1:
        mask[0, :] = 0.0  # one all-invalid sample
        mask[1, :6] = 0.0
    if all_invalid:
        mask.zero_()
    x[:, 2::4] = conf
    x[:, 3::4] = mask
    return x.float()


def _counts() -> dict[str, dict[str, Any]]:
    return {
        "M0": {"variant": "M0", "kwargs": {}, "expected_params": 16456},
        "M1": {"variant": "M1", "kwargs": {}, "expected_params": 4009},
        "M1_bias_none": {"variant": "M1", "kwargs": {"attention_bias": "none"}, "expected_params": 4009},
        "M1_joint_embedding": {"variant": "M1", "kwargs": {"use_joint_embedding": True}, "expected_params": 4457},
        "M1_bias_none_joint_embedding": {
            "variant": "M1", "kwargs": {"attention_bias": "none", "use_joint_embedding": True}, "expected_params": 4457,
        },
    }


def check_param_counts_and_architecture() -> dict[str, Any]:
    counts: dict[str, int] = {}
    for tag, spec in _counts().items():
        T.set_seed(101)
        model = M.build_model(spec["variant"], **spec["kwargs"])
        n = M.count_parameters(model)
        counts[tag] = n
        assert n == spec["expected_params"], f"{tag}: expected {spec['expected_params']} params, got {n}"
        assert sum(p.numel() for p in model.parameters()) == n
    m0 = M.build_model("M0")
    assert isinstance(m0, M.BaselineMLP) and m0.variant == "M0"
    assert (m0.fc1.in_features, m0.fc1.out_features) == (56, 128)
    assert (m0.fc2.in_features, m0.fc2.out_features) == (128, 64)
    assert (m0.head.in_features, m0.head.out_features) == (64, 8)
    assert isinstance(m0.bn1, nn.BatchNorm1d) and isinstance(m0.bn2, nn.BatchNorm1d)
    assert m0.drop1.p == 0.3 and m0.drop2.p == 0.2
    m1 = M.build_model("M1")
    assert isinstance(m1, M.GatedJointAttentionMLP) and m1.variant == "M1"
    assert m1.attn_dim == 32 and m1.hidden_dim == 64
    assert m1.attention_bias == "conf" and m1.use_joint_embedding is False
    assert m1.conf_index == 2 and m1.mask_index == 3
    assert m1.dropout == (0.3, 0.2)
    # ablation / architecture options actually change the right pieces
    m1b = M.build_model("M1", attention_bias="none")
    m1j = M.build_model("M1", use_joint_embedding=True)
    assert m1b.attention_bias == "none" and m1b.joint_embedding is None
    assert m1j.joint_embedding is not None and tuple(m1j.joint_embedding.weight.shape) == (14, 32)
    assert counts["M1_joint_embedding"] - counts["M1"] == 14 * 32
    # unknown / mismatched args are rejected
    try:
        M.build_model("M0", attn_dim=16)
    except TypeError:
        pass
    else:
        raise AssertionError("M0 unexpectedly accepted attn_dim")
    try:
        M.build_model("M9")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown variant unexpectedly accepted")
    return {"param_counts": counts, "M0_hidden": [128, 64], "M1_attn_dim": 32, "M1_hidden_dim": 64,
            "expected": {k: v["expected_params"] for k, v in _counts().items()}}


def check_forward_backward(device: torch.device) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for tag, spec in _counts().items():
        T.set_seed(2024)
        model = M.build_model(spec["variant"], **spec["kwargs"]).to(device)
        model.train()
        x = synthetic_features(8, seed=11).to(device)
        y = torch.arange(8, dtype=torch.long, device=device)
        logits = model.forward_logits(x)
        probs = model(x)
        assert logits.shape == (8, 8), f"{tag}: logits shape {tuple(logits.shape)}"
        assert probs.shape == (8, 8), f"{tag}: probs shape {tuple(probs.shape)}"
        assert torch.isfinite(logits).all() and torch.isfinite(probs).all(), f"{tag}: non-finite forward output"
        assert torch.allclose(probs.sum(-1), torch.ones(8, device=device), atol=1e-5)
        assert (probs >= 0).all() and (probs <= 1).all()
        loss = F.cross_entropy(logits, y)
        assert torch.isfinite(loss), f"{tag}: non-finite loss"
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None for g in grads), f"{tag}: missing gradients"
        assert all(torch.isfinite(g).all() for g in grads), f"{tag}: non-finite gradient"
        grad_norm = float(torch.sqrt(sum((g.detach().float() ** 2).sum() for g in grads)).item())
        assert grad_norm > 0 and math.isfinite(grad_norm), f"{tag}: bad grad norm {grad_norm}"
        result[tag] = {"output_shape": [8, 8], "loss": round(float(loss.item()), 6),
                       "grad_norm": round(grad_norm, 6), "params": M.count_parameters(model)}
    return result


def check_eval_softmax_contract() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for tag, spec in _counts().items():
        T.set_seed(77)
        model = M.build_model(spec["variant"], **spec["kwargs"]).eval()
        x = synthetic_features(8, seed=11)
        with torch.no_grad():
            logits = model.forward_logits(x)
            probs = model(x)
            again = model(x, return_logits=True)
            p2 = model.predict_proba(x)
            l2 = model.predict_logits(x)
        assert torch.equal(logits, again), f"{tag}: forward(return_logits=True) mismatch"
        assert torch.equal(logits, l2), f"{tag}: predict_logits mismatch"
        assert torch.allclose(probs, torch.softmax(logits, dim=-1), atol=1e-6), f"{tag}: not softmax(logits)"
        assert torch.allclose(probs, p2, atol=0), f"{tag}: predict_proba mismatch"
        assert torch.allclose(probs.sum(-1), torch.ones(8), atol=1e-6)
        result[tag] = {"output_shape": list(probs.shape), "row_sum_min": float(probs.sum(-1).min()),
                       "row_sum_max": float(probs.sum(-1).max())}
    return result


def _manual_attention(model: M.GatedJointAttentionMLP, x: torch.Tensor) -> torch.Tensor:
    """按公开公式重算 attention（白盒校验）。"""
    h, conf, valid = model._encode(x)
    score = model.attn_score(h).squeeze(-1)
    if model.attention_bias == "conf":
        score = score + torch.log(conf.clamp(min=0.0, max=1.0) + model.reliability_eps)
    score = score.masked_fill(~valid, -1e9)
    attn = torch.softmax(score, dim=1) * valid.to(score.dtype)
    return attn / attn.sum(dim=1, keepdim=True).clamp_min(1e-12)


def check_m1_masking() -> dict[str, Any]:
    result: dict[str, Any] = {}
    devices = [torch.device("cpu")]
    for bias in ("conf", "none"):
        for emb in (False, True):
            tag = f"bias_{bias}_joint_emb_{int(emb)}"
            T.set_seed(7)
            model = M.build_model("M1", attention_bias=bias, use_joint_embedding=emb).eval()
            x = synthetic_features(8, seed=21)
            valid = x[:, 3::4] > 0.5
            assert not bool(valid[0].any()), "synthetic row 0 should be all-invalid"
            attn = model.attention_weights(x).detach()
            assert attn.shape == (8, 14) and torch.isfinite(attn).all()
            assert (attn >= 0).all(), "negative attention"
            assert float(attn[~valid].abs().max()) == 0.0, "invalid joints must have attention exactly 0"
            row_sums = attn.sum(dim=1)
            rows_valid = valid.any(dim=1)
            assert torch.allclose(row_sums[rows_valid], torch.ones(int(rows_valid.sum())), atol=1e-6)
            assert float(row_sums[~rows_valid].abs().max()) == 0.0
            with torch.no_grad():
                expected = _manual_attention(model, x)
            formula_err = float((attn - expected).abs().max())
            assert formula_err <= 1e-6, f"{tag}: attention formula mismatch {formula_err}"

            # all-invalid: forward finite, softmax valid, attention all zero, rows identical
            xa = x.clone()
            xa[:, 3::4] = 0.0
            with torch.no_grad():
                la = model.forward_logits(xa)
                pa = model(xa)
                aa = model.attention_weights(xa).detach()
            assert torch.isfinite(la).all() and torch.isfinite(pa).all(), f"{tag}: all-invalid produced non-finite"
            assert torch.allclose(pa.sum(-1), torch.ones(8), atol=1e-5)
            assert float(aa.abs().max()) == 0.0, f"{tag}: all-invalid attention should be 0"
            assert torch.allclose(la, la[0:1].expand_as(la), atol=1e-6), f"{tag}: all-invalid logits should be identical (zero aggregate)"

            # masked (invalid) joints do not participate: randomize all their non-mask inputs
            x2 = x.clone()
            feat2 = x2.view(8, 14, 4)
            g = torch.Generator().manual_seed(99)
            garbage = torch.randn(8, 14, 3, generator=g) * 100.0
            feat2[:, :, :3][~valid] = garbage[~valid]
            with torch.no_grad():
                l_orig = model.forward_logits(x)
                l2 = model.forward_logits(x2)
                a2 = model.attention_weights(x2).detach()
            masked_diff = float((l2 - l_orig).abs().max())
            assert masked_diff <= 1e-7, f"{tag}: invalid joints leaked into output (max diff {masked_diff})"
            attn_diff = float((a2 - attn).abs().max())
            assert attn_diff <= 1e-7

            # sanity: perturbing a valid joint (joint 0 is valid for rows 2..7) DOES change logits
            x3 = x.clone()
            f3 = x3.view(8, 14, 4)
            f3[:, 0, 0] += 1.5
            with torch.no_grad():
                l3 = model.forward_logits(x3)
            sens = float((l3 - l_orig).abs().max())
            assert sens > 1e-7, f"{tag}: valid joint perturbation had no effect"

            result[tag] = {
                "attention_invalid_max": float(attn[~valid].abs().max()),
                "attention_formula_max_err": formula_err,
                "all_invalid_forward_finite": True,
                "all_invalid_attention_zero": True,
                "invalid_inputs_logit_max_diff": masked_diff,
                "invalid_inputs_attn_max_diff": attn_diff,
                "valid_perturbation_logit_max_diff": sens,
            }

    # train-mode forward/backward with an all-invalid batch must stay finite (BN + masked softmax)
    T.set_seed(13)
    mt = M.build_model("M1").train()
    xa = synthetic_features(8, seed=21, all_invalid=True)
    loss = F.cross_entropy(mt.forward_logits(xa), torch.arange(8))
    assert torch.isfinite(loss), "all-invalid train-mode loss non-finite"
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in mt.parameters() if p.grad is not None)
    result["all_invalid_train_mode"] = {"loss": round(float(loss.item()), 6), "grads_finite": True}

    # bias conf vs no-bias ablation. 注意：confidence 同时是 4 维关节输入的通道之一，
    # 所以即使没有显式 bias，改 conf 也会经共享编码器改变 h。要单独验证显式 log(conf+eps) 项，
    # 固定同一 h，只翻转传给 _attention 的 conf 张量。
    T.set_seed(17)
    mc = M.build_model("M1", attention_bias="conf").eval()
    mn = M.build_model("M1", attention_bias="none").eval()
    mn.load_state_dict(mc.state_dict())
    x = synthetic_features(8, seed=33)
    conf = x[:, 2::4]
    valid = x[:, 3::4] > 0.5
    with torch.no_grad():
        h_fixed, _, _ = mc._encode(x)
        ac1 = mc._attention(h_fixed, conf, valid)
        ac2 = mc._attention(h_fixed, 1.0 - conf, valid)
        an1 = mn._attention(h_fixed, conf, valid)
        an2 = mn._attention(h_fixed, 1.0 - conf, valid)
        # no-bias: 必须等于不加 log(conf+eps) 的 masked softmax(score)
        score = mn.attn_score(h_fixed).squeeze(-1).masked_fill(~valid, -1e9)
        ref = torch.softmax(score, dim=1) * valid.to(score.dtype)
        ref = ref / ref.sum(dim=1, keepdim=True).clamp_min(1e-12)
    d_conf = float((ac1 - ac2).abs().max())
    d_none = float((an1 - an2).abs().max())
    no_bias_formula_err = float((an1 - ref).abs().max())
    assert d_conf > 1e-5, "confidence bias had no measurable effect on attention"
    assert d_none <= 1e-8, f"attention_bias='none' should not depend on conf given fixed h (diff={d_none})"
    assert no_bias_formula_err <= 1e-6, f"bias='none' attention != masked softmax(score): {no_bias_formula_err}"
    result["bias_ablation"] = {"conf_attention_diff_when_conf_flipped": d_conf,
                               "none_attention_diff_when_conf_flipped": d_none,
                               "none_attention_vs_plain_softmax_max_err": no_bias_formula_err}
    return result


def check_checkpoint_roundtrip(out_dir: Path) -> dict[str, Any]:
    ckpt_dir = Path(out_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}
    for tag, variant, kw in (("M0", "M0", {}), ("M1", "M1", {"use_joint_embedding": True})):
        T.set_seed(55)
        model = M.build_model(variant, **kw).eval()
        x = synthetic_features(8, seed=5)
        with torch.no_grad():
            before = model(x)
        path = ckpt_dir / f"roundtrip_{tag}.pth"
        payload = M.save_model_checkpoint(
            path, model, epoch=3, metrics={"val": {"macro_f1": 0.5}}, run_config={"note": "smoke"},
            class_names=CLASS_NAMES, extra={"seed": 7, "smoke": True},
        )
        loaded = M.load_checkpoint(path, map_location="cpu")
        assert loaded["epoch"] == 3 and loaded["variant"] == variant
        assert loaded["class_names"] == CLASS_NAMES
        assert loaded.get("smoke") is True and loaded.get("seed") == 7
        restored = M.model_from_checkpoint(loaded).eval()
        with torch.no_grad():
            after = restored(x)
        diff = float((before - after).abs().max())
        assert diff <= 1e-7, f"{tag}: save/load output diff {diff}"
        sd_ok = all(torch.equal(model.state_dict()[k].cpu(), restored.state_dict()[k].cpu()) for k in model.state_dict())
        assert sd_ok, f"{tag}: state_dict mismatch after load"
        assert payload["model_config"] == restored.model_config()
        result[tag] = {"path": str(path), "max_abs_diff": diff, "state_dict_equal": True,
                       "param_count": M.count_parameters(restored)}
    return result


def _determinism_run(variant: str, seed: int, steps: int = 3) -> tuple[list[float], list[torch.Tensor]]:
    T.set_seed(seed, deterministic=True)
    model = M.build_model(variant)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(32, 56, generator=g)
    x[:, 3::4] = 1.0
    x[:2, 3::4] = 0.0
    y = torch.arange(32) % 8
    model.train()
    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model.forward_logits(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    state = [p.detach().clone() for p in model.parameters()]
    return losses, state


def check_determinism() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for variant in ("M0", "M1"):
        l1, s1 = _determinism_run(variant, seed=777)
        l2, s2 = _determinism_run(variant, seed=777)
        assert l1 == l2, f"{variant}: losses differ across identical seeded runs: {l1} vs {l2}"
        assert len(s1) == len(s2) and all(torch.equal(a, b) for a, b in zip(s1, s2)), f"{variant}: params differ"
        result[variant] = {"steps": 3, "losses": l1, "params_bitwise_equal": True, "losses_equal": True}
    return result


def check_cli_help() -> dict[str, Any]:
    script = str(HERE / "train_mlp.py")
    p = subprocess.run([sys.executable, script, "--help"], cwd=str(HERE), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert p.returncode == 0, f"train --help failed: {p.stderr[-500:]}"
    out = p.stdout
    for token in ("train", "eval", "M0", "M1"):
        assert token in out, f"--help missing {token}"
    p2 = subprocess.run([sys.executable, script, "train", "--help"], cwd=str(HERE), capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    assert p2.returncode == 0
    out2 = p2.stdout
    for token in ("--variant", "--seed", "--epochs", "--batch-size", "--lr", "--weight-decay", "--dropout",
                  "--class-weighting", "--label-smoothing", "--out-dir", "--device"):
        assert token in out2, f"train --help missing {token}"
    p3 = subprocess.run([sys.executable, script, "eval", "--help"], cwd=str(HERE), capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    assert p3.returncode == 0
    out3 = p3.stdout
    for token in ("--run-dir", "--split", "val", "test", "--checkpoint"):
        assert token in out3, f"eval --help missing {token}"
    return {"train_help_chars": len(out2), "eval_help_chars": len(out3)}


# ===========================================================================
# GPU micro-benchmark（仅 CUDA 可用时；小测试，不训练）
# ===========================================================================
def run_gpu_benchmark(out_dir: Path, batch_size: int = 256, fwd_iters: int = 20, train_iters: int = 10) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"status": "skipped", "reason": "torch.cuda.is_available() is False"}
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    result: dict[str, Any] = {
        "status": "ran",
        "device": str(device),
        "device_name": props.name,
        "total_memory_bytes": int(props.total_memory),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "batch_size": int(batch_size),
        "forward_iters": int(fwd_iters),
        "train_step_iters": int(train_iters),
        "variants": {},
    }
    for variant in ("M0", "M1"):
        T.set_seed(123, deterministic=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = M.build_model(variant).to(device)
        params = M.count_parameters(model)
        params_bytes = int(
            sum(p.numel() * p.element_size() for p in model.parameters())
            + sum(b.numel() * b.element_size() for b in model.buffers())
        )
        allocated_after_model = int(torch.cuda.memory_allocated())
        x = synthetic_features(batch_size, seed=11).to(device)
        y = (torch.arange(batch_size, dtype=torch.long) % 8).to(device)

        # --- eval-mode forward latency (batch) ---
        model.eval()
        with torch.no_grad():
            for _ in range(5):
                out_eval = model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(int(fwd_iters)):
                out_eval = model(x)
        torch.cuda.synchronize()
        eval_ms = (time.perf_counter() - t0) * 1000.0 / float(fwd_iters)
        eval_peak = int(torch.cuda.max_memory_allocated())
        assert bool(torch.isfinite(out_eval).all()), "non-finite eval output on GPU"

        # --- single-sample forward latency (batch=1) ---
        x1 = synthetic_features(1, seed=12).to(device)
        with torch.no_grad():
            for _ in range(5):
                model(x1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(int(fwd_iters)):
                model(x1)
        torch.cuda.synchronize()
        batch1_ms = (time.perf_counter() - t0) * 1000.0 / float(fwd_iters)

        # --- train step latency (forward + CE + backward + AdamW step) ---
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(2):  # warmup creates AdamW state before measuring
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model.forward_logits(x), y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(int(train_iters)):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model.forward_logits(x), y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        train_ms = (time.perf_counter() - t0) * 1000.0 / float(train_iters)
        train_peak = int(torch.cuda.max_memory_allocated())
        train_reserved = int(torch.cuda.max_memory_reserved())
        assert bool(torch.isfinite(loss)), "non-finite train loss on GPU"

        result["variants"][variant] = {
            "params": int(params),
            "params_bytes": params_bytes,
            "allocated_after_model_bytes": allocated_after_model,
            "eval_batch_ms": round(eval_ms, 4),
            "eval_per_sample_ms": round(eval_ms / float(batch_size), 6),
            "eval_batch1_ms": round(batch1_ms, 4),
            "train_step_ms": round(train_ms, 4),
            "train_step_per_sample_ms": round(train_ms / float(batch_size), 6),
            "eval_peak_memory_allocated_bytes": eval_peak,
            "train_peak_memory_allocated_bytes": train_peak,
            "train_peak_memory_reserved_bytes": train_reserved,
            "train_step_loss": float(loss.detach()),
        }
        del model, opt, x, y, x1, out_eval
        torch.cuda.empty_cache()

    report_path = Path(out_dir) / "gpu_benchmark.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(result), fh, ensure_ascii=False, indent=2)
    result["report_path"] = str(report_path)
    return result


# ===========================================================================
# 真实数据：只取 train 的一个 batch 做 1 次前向/反向 + 1 个 AdamW step
# ===========================================================================
def check_real_data(data_dir: Path, device: torch.device, seed: int = 1234) -> dict[str, Any]:
    data_dir = Path(data_dir)
    required = ("features.npy", "labels.npy", "splits.json", "dataset_meta.json")
    missing = [name for name in required if not (data_dir / name).is_file()]
    if missing:
        return {"status": "skipped", "reason": f"real dataset not complete under {data_dir}: missing {missing}"}
    meta = T.load_metadata(data_dir)
    n_total = T._n_samples(data_dir)
    splits = T.load_splits(data_dir, n_samples=n_total)
    checks = T.split_checks(splits, n_total)
    X, y, _idx = T.load_split_arrays(data_dir, "train", meta, splits)
    profile = T._split_profile(X, y, meta)
    rng = np.random.default_rng(int(seed))
    n_take = int(min(64, len(y)))
    sel = np.sort(rng.choice(int(len(y)), size=n_take, replace=False))
    xb = np.ascontiguousarray(X[sel], dtype=np.float32)
    yb = np.ascontiguousarray(y[sel], dtype=np.int64)
    feat = xb.reshape(len(xb), int(meta["num_joints"]), int(meta["num_channels"]))
    batch_mask = feat[:, :, int(meta["mask_index"])] > 0.5
    result: dict[str, Any] = {
        "status": "ran",
        "data_dir": str(data_dir),
        "n_total": int(n_total),
        "split_sizes": checks["sizes"],
        "split_checks": checks,
        "class_names": meta["class_names"],
        "channels": meta["channels"],
        "build_version": meta["build_version"],
        "standardization_present": meta["standardization"] is not None,
        "train_profile": profile,
        "batch": {
            "rows": n_take,
            "source": "seeded random rows from train split only",
            "seed": int(seed),
            "all_invalid_rows": int((batch_mask.sum(axis=1) == 0).sum()),
            "valid_joint_ratio": float(batch_mask.mean()),
        },
        "variants": {},
        "val_evaluated": False,
        "test_evaluated": False,
        "note": "smoke only: one forward/backward + one AdamW step on one train batch; no epochs, no val/test",
    }
    for variant in ("M0", "M1"):
        T.set_seed(int(seed) + (0 if variant == "M0" else 1), deterministic=True)
        model = M.build_model(variant).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        xt = torch.from_numpy(xb).to(device)
        yt = torch.from_numpy(yb).to(device)
        opt.zero_grad(set_to_none=True)
        logits = model.forward_logits(xt)
        loss = F.cross_entropy(logits, yt)
        assert bool(torch.isfinite(loss)), f"{variant}: non-finite loss on real train batch"
        loss.backward()
        grad_sq = 0.0
        n_no_grad = 0
        for p in model.parameters():
            if p.grad is None:
                n_no_grad += 1
                continue
            assert bool(torch.isfinite(p.grad).all()), f"{variant}: non-finite gradient on real train batch"
            grad_sq += float(p.grad.detach().float().pow(2).sum())
        grad_norm = math.sqrt(grad_sq)
        assert grad_sq > 0.0, f"{variant}: zero gradient on real train batch"
        opt.step()
        model.eval()
        with torch.no_grad():
            loss_after = float(F.cross_entropy(model.forward_logits(xt), yt))
        assert math.isfinite(loss_after), f"{variant}: non-finite loss after step"
        item: dict[str, Any] = {
            "params": M.count_parameters(model),
            "loss_before": float(loss.detach()),
            "loss_after_one_step_eval_mode": loss_after,
            "grad_norm": grad_norm,
            "params_without_grad": n_no_grad,
            "optimizer_steps": 1,
            "epochs": 0,
        }
        if variant == "M1":
            with torch.no_grad():
                attn = model.attention_weights(xt).detach().cpu().numpy()
            invalid_vals = attn[~batch_mask]
            invalid_max = float(np.abs(invalid_vals).max()) if invalid_vals.size else 0.0
            assert invalid_max <= 1e-7, f"M1: invalid-joint attention not zero on real batch: {invalid_max}"
            row_sums = attn.sum(axis=1)
            assert np.isfinite(attn).all()
            assert np.allclose(row_sums, 1.0, atol=1e-5), "M1: attention rows do not sum to 1"
            item["attention_invalid_max_abs"] = invalid_max
            item["attention_row_sum_min"] = float(row_sums.min())
            item["attention_row_sum_max"] = float(row_sums.max())
            item["all_invalid_rows_in_batch"] = int((batch_mask.sum(axis=1) == 0).sum())
        result["variants"][variant] = item
    return result


# ===========================================================================
# E2E：在 smoke/e2e 里造小合成数据，用 train_mlp.py CLI 真跑 2 个 epoch
# （不是正式训练；也不接触 data/mlp_dslmf_v1 的 test split）
# ===========================================================================
E2E_CLASS_NAMES = [
    "walking", "sitting", "standing", "operation",
    "stoop", "lean_against", "tumble", "climb_over",
]


def _load_json_file(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_history_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _run_cli(cmd: list[str], log_path: Path) -> subprocess.CompletedProcess:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.perf_counter() - t0
    body = (
        "$ " + subprocess.list2cmdline(cmd) + f"\n[exit={p.returncode}, elapsed={elapsed:.2f}s]\n\n"
        + (p.stdout or "") + "\n--- stderr ---\n" + (p.stderr or "")
    )
    log_path.write_text(body, encoding="utf-8")
    return p


def _write_e2e_dataset(data_dir: Path) -> dict[str, Any]:
    """480 行合成数据：8 类 x 60，分层每类 train40/val10/test10；6% 全无效、约 24% 部分无效。"""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261224)
    n_classes = 8
    per_class = 60
    labels = np.repeat(np.arange(n_classes, dtype=np.int64), per_class)
    rng.shuffle(labels)
    n = int(labels.size)
    centers = rng.normal(0.0, 0.9, size=(n_classes, M.FEATURE_DIM)).astype(np.float32)
    x = (centers[labels] + rng.normal(0.0, 0.8, size=(n, M.FEATURE_DIM))).astype(np.float32)
    mask = np.ones((n, M.NUM_JOINTS), dtype=np.float32)
    for i in range(n):
        r = float(rng.random())
        if r < 0.06:
            mask[i] = 0.0
        elif r < 0.30:
            k = int(rng.integers(6, 13))
            keep = rng.choice(M.NUM_JOINTS, size=k, replace=False)
            mask[i] = 0.0
            mask[i, keep] = 1.0
    conf = rng.uniform(0.25, 1.0, size=(n, M.NUM_JOINTS)).astype(np.float32)
    x[:, 2::4] = conf
    x[:, 3::4] = mask
    split_parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for c in range(n_classes):
        ids = np.where(labels == c)[0]
        ids = rng.permutation(ids)
        split_parts["train"].append(ids[:40])
        split_parts["val"].append(ids[40:50])
        split_parts["test"].append(ids[50:60])
    splits = {k: np.sort(np.concatenate(v)).astype(np.int64) for k, v in split_parts.items()}
    covered = np.concatenate([splits[k] for k in ("train", "val", "test")])
    assert covered.size == n and np.unique(covered).size == n, "synthetic splits must cover all rows exactly once"
    np.save(data_dir / "features.npy", x.astype(np.float32))
    np.save(data_dir / "labels.npy", labels.astype(np.int64))
    with open(data_dir / "splits.json", "w", encoding="utf-8") as fh:
        json.dump({k: v.tolist() for k, v in splits.items()}, fh)
    meta = {
        "dataset": "synthetic_mlp_smoke_e2e",
        "build_version": "synthetic-e2e-v1",
        "schema_version": 1,
        "num_samples": int(n),
        "num_joints": M.NUM_JOINTS,
        "num_channels": M.NUM_CHANNELS,
        "num_classes": M.NUM_CLASSES,
        "feature_dim": M.FEATURE_DIM,
        "class_names": list(E2E_CLASS_NAMES),
        "channels": ["x_std", "y_std", "confidence", "valid_mask"],
        "valid_mask_definition": "synthetic: channel 3 == 1.0 valid joint, 0.0 invalid; all-zero rows are all-invalid.",
        "standardization": {"note": "synthetic e2e smoke data; no fitting by the train script"},
        "stats": {"source": "gaussian class centers + noise (smoke only)"},
    }
    with open(data_dir / "dataset_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    tr = splits["train"]
    tr_mask = mask[tr]
    tr_valid = tr_mask.sum(axis=1)
    return {
        "n": int(n),
        "split_sizes": {k: int(v.size) for k, v in splits.items()},
        "train_class_counts": np.bincount(labels[tr], minlength=n_classes).astype(int).tolist(),
        "train_all_invalid_rows": int((tr_valid == 0).sum()),
        "train_partial_rows": int(((tr_valid > 0) & (tr_valid < M.NUM_JOINTS)).sum()),
        "train_valid_joint_ratio": float(tr_mask.mean()),
        "data_dir": str(data_dir),
    }


def _verify_run_dir(run_dir: Path, variant: str, epochs: int, expected_params: int) -> dict[str, Any]:
    """验证一次 train_mlp.py 运行的产物、选模规则与不读 test 的约束。"""
    for name in ("run_config.json", "history.csv", "metrics.json", "best_model.pth", "last_model.pth"):
        assert (run_dir / name).is_file(), f"missing artifact {run_dir / name}"
    rc = _load_json_file(run_dir / "run_config.json")
    mt = _load_json_file(run_dir / "metrics.json")
    cols, rows = _read_history_csv(run_dir / "history.csv")
    assert cols == T.history_columns(8), f"history columns mismatch (got {len(cols)} cols)"
    assert [int(r["epoch"]) for r in rows] == list(range(1, epochs + 1)), "history epoch sequence mismatch"
    assert rc["status"] == "completed" and int(rc["epochs_completed"]) == epochs
    assert rc["test_evaluated"] is False and rc["test_untouched"] is True
    assert rc["normalization"]["refit"] is False
    assert rc["variant"] == variant and rc["model_config"]["variant"] == variant
    assert int(rc["param_count"]) == int(expected_params) == int(mt["param_count"]), "param count mismatch"
    assert rc["split_checks"]["coverage_complete"] is True
    assert len(rc["class_weighting"]["weights"]) == 8
    for fname in ("features.npy", "labels.npy", "splits.json", "dataset_meta.json"):
        assert fname in rc["data_files"] and len(rc["data_files"][fname]["sha256"]) == 64
    # 选模规则独立复算：val macro-F1 最大；平手取 val loss 小；再平手取更早 epoch
    best_ep = None
    best_f1: float | None = None
    best_loss: float | None = None
    for r in rows:
        f1 = float(r["val_macro_f1"])
        vl = float(r["val_loss"])
        ep = int(r["epoch"])
        if best_f1 is None or f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and vl < best_loss - 1e-12):
            best_ep, best_f1, best_loss = ep, f1, vl
    assert int(mt["best_epoch"]) == int(best_ep), f"best_epoch {mt['best_epoch']} != history rule {best_ep}"
    assert int(rc["best_epoch"]) == int(best_ep)
    best_row = rows[int(best_ep) - 1]
    last_row = rows[-1]
    assert int(best_row["is_best"]) == 1, "best epoch row must be flagged is_best=1"
    for key in ("accuracy", "macro_f1", "loss"):
        assert abs(float(mt["best_val"][key]) - float(best_row["val_" + key])) <= 1e-9, f"best_val.{key} != history"
        assert abs(float(mt["last_val"][key]) - float(last_row["val_" + key])) <= 1e-9, f"last_val.{key} != history"
    assert int(mt["epochs_completed"]) == epochs
    assert not [p.name for p in run_dir.iterdir() if p.name.startswith("eval_")], "train must not write eval_* files"
    cb = M.load_checkpoint(run_dir / "best_model.pth", map_location="cpu")
    cl = M.load_checkpoint(run_dir / "last_model.pth", map_location="cpu")
    assert int(cb["epoch"]) == int(best_ep) and int(cl["epoch"]) == epochs, "checkpoint epochs mismatch"
    assert cb["variant"] == variant and cl["variant"] == variant
    return {
        "variant": variant,
        "best_epoch": int(best_ep),
        "best_val_macro_f1": float(mt["best_val"]["macro_f1"]),
        "best_val_accuracy": float(mt["best_val"]["accuracy"]),
        "last_val_macro_f1": float(mt["last_val"]["macro_f1"]),
        "history_rows": len(rows),
        "history_columns": len(cols),
        "param_count": int(mt["param_count"]),
        "test_evaluated": False,
        "normalization_refit": False,
    }


def run_e2e(out_dir: Path, epochs: int = 2, seed: int = 7) -> dict[str, Any]:
    e2e_dir = Path(out_dir) / "e2e"
    if e2e_dir.exists():
        shutil.rmtree(e2e_dir)
    e2e_dir.mkdir(parents=True, exist_ok=True)
    data_dir = e2e_dir / "synthetic_data"
    logs = e2e_dir / "logs"
    runs = e2e_dir / "runs"
    evals = e2e_dir / "eval"
    for d in (logs, runs, evals):
        d.mkdir(parents=True, exist_ok=True)
    ds = _write_e2e_dataset(data_dir)
    checks: list[dict[str, Any]] = []
    py = sys.executable
    script = str(HERE / "train_mlp.py")
    base = [
        py, script, "train", "--seed", str(seed), "--epochs", str(epochs), "--batch-size", "64",
        "--lr", "0.001", "--device", "cpu", "--num-threads", "1", "--data-dir", str(data_dir),
    ]
    m0_dir = runs / f"M0_seed{seed}"
    m0_repeat = runs / f"M0_seed{seed}_repeat"
    m1_dir = runs / f"M1_seed{seed}"

    def c_ds() -> dict[str, Any]:
        assert ds["n"] == 480
        assert ds["split_sizes"] == {"train": 320, "val": 80, "test": 80}
        assert ds["train_all_invalid_rows"] > 0 and ds["train_partial_rows"] > 0
        assert min(ds["train_class_counts"]) == 40
        return ds

    _record(checks, "e2e/dataset_contract", c_ds)

    # ---- M0 train (CLI) ----
    p_m0 = _run_cli(base + ["--variant", "M0", "--out-dir", str(m0_dir)], logs / "m0_train.log")

    def c_m0() -> dict[str, Any]:
        assert p_m0.returncode == 0, f"M0 train rc={p_m0.returncode}: {(p_m0.stderr or '')[-800:]}"
        return _verify_run_dir(m0_dir, "M0", epochs, 16456)

    _record(checks, "e2e/m0_train_artifacts", c_m0)

    # ---- M0 same seed repeat -> identical (except time_sec) ----
    p_rep = _run_cli(base + ["--variant", "M0", "--out-dir", str(m0_repeat)], logs / "m0_repeat.log")

    def c_rep() -> dict[str, Any]:
        assert p_rep.returncode == 0, f"M0 repeat rc={p_rep.returncode}: {(p_rep.stderr or '')[-800:]}"
        _, h1 = _read_history_csv(m0_dir / "history.csv")
        _, h2 = _read_history_csv(m0_repeat / "history.csv")
        assert len(h1) == len(h2) == epochs
        for r1, r2 in zip(h1, h2):
            for k in r1:
                if k == "time_sec":
                    continue
                assert str(r1[k]) == str(r2[k]), f"history differs at epoch {r1['epoch']} col {k}: {r1[k]} vs {r2[k]}"
        mt1 = _load_json_file(m0_dir / "metrics.json")
        mt2 = _load_json_file(m0_repeat / "metrics.json")
        assert mt1["best_val"] == mt2["best_val"], "best_val metrics differ across identical seeded runs"
        return {"epochs": epochs, "history_identical_except_time_sec": True, "best_val_identical": True, "best_epoch": int(mt1["best_epoch"])}

    _record(checks, "e2e/m0_determinism_repeat", c_rep)

    # ---- non-empty out-dir without --overwrite must be refused ----
    p_refuse = _run_cli(base + ["--variant", "M0", "--out-dir", str(m0_dir)], logs / "m0_no_overwrite.log")

    def c_refuse() -> dict[str, Any]:
        assert p_refuse.returncode != 0, "train should refuse a non-empty out-dir without --overwrite"
        combined = (p_refuse.stdout or "") + (p_refuse.stderr or "")
        assert "not empty" in combined, f"expected 'not empty' in error; got: {combined[-600:]}"
        _, h = _read_history_csv(m0_dir / "history.csv")
        assert len(h) == epochs, "refused run must not clobber existing history"
        return {"returncode": int(p_refuse.returncode), "error_mentions_not_empty": True, "history_rows_after_refusal": len(h)}

    _record(checks, "e2e/refuse_nonempty_outdir", c_refuse)

    # ---- --overwrite rerun succeeds and stays deterministic ----
    p_ow = _run_cli(base + ["--variant", "M0", "--out-dir", str(m0_repeat), "--overwrite"], logs / "m0_repeat_overwrite.log")

    def c_ow() -> dict[str, Any]:
        assert p_ow.returncode == 0, f"overwrite rc={p_ow.returncode}: {(p_ow.stderr or '')[-800:]}"
        detail = _verify_run_dir(m0_repeat, "M0", epochs, 16456)
        _, h1 = _read_history_csv(m0_dir / "history.csv")
        _, h2 = _read_history_csv(m0_repeat / "history.csv")
        for r1, r2 in zip(h1, h2):
            for k in r1:
                if k == "time_sec":
                    continue
                assert str(r1[k]) == str(r2[k]), f"overwrite rerun history differs at {k}"
        detail["history_identical_to_first_run"] = True
        return detail

    _record(checks, "e2e/overwrite_rerun_ok", c_ow)

    # ---- eval --split val on M0 best ----
    m0_val_json = evals / "M0_val.json"
    p_ev = _run_cli(
        [py, script, "eval", "--run-dir", str(m0_dir), "--split", "val", "--device", "cpu",
         "--num-threads", "1", "--out", str(m0_val_json), "--save-predictions"],
        logs / "eval_m0_val.log",
    )

    def c_ev() -> dict[str, Any]:
        assert p_ev.returncode == 0, f"eval val rc={p_ev.returncode}: {(p_ev.stderr or '')[-800:]}"
        ev = _load_json_file(m0_val_json)
        mt = _load_json_file(m0_dir / "metrics.json")
        assert ev["split"] == "val" and ev["n_samples"] == 80 and ev["variant"] == "M0"
        assert ev["checkpoint_epoch"] == mt["best_epoch"]
        for k in ("accuracy", "macro_f1", "loss"):
            assert abs(float(ev["metrics"][k]) - float(mt["best_val"][k])) <= 1e-4, f"eval best {k} mismatch"
        pred_path = evals / "M0_val_predictions.npz"
        assert pred_path.is_file(), "--save-predictions did not write npz"
        z = np.load(pred_path)
        assert set(z.files) == {"probs", "y_true", "y_pred", "row_indices"}
        probs = z["probs"]
        assert probs.shape == (80, 8) and np.isfinite(probs).all()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        assert np.array_equal(probs.argmax(axis=1), z["y_pred"]), "argmax(probs) != y_pred"
        _, y_val, idx_val = T.load_split_arrays(data_dir, "val")
        assert np.array_equal(z["y_true"], y_val)
        assert z["row_indices"].tolist() == idx_val.tolist(), "npz row_indices != split val indices"
        assert z["row_indices"].tolist() == T.load_splits(data_dir)["val"].tolist()
        return {"split": "val", "n_samples": 80, "checkpoint_epoch": ev["checkpoint_epoch"],
                "metrics_macro_f1": ev["metrics"]["macro_f1"], "predictions_npz": pred_path.name}

    _record(checks, "e2e/eval_val_matches_best", c_ev)

    # ---- eval --split test (SYNTHETIC data only) ----
    m0_test_json = evals / "M0_test.json"
    p_evt = _run_cli(
        [py, script, "eval", "--run-dir", str(m0_dir), "--split", "test", "--device", "cpu",
         "--num-threads", "1", "--out", str(m0_test_json)],
        logs / "eval_m0_test.log",
    )

    def c_evt() -> dict[str, Any]:
        assert p_evt.returncode == 0, f"eval test rc={p_evt.returncode}: {(p_evt.stderr or '')[-800:]}"
        ev = _load_json_file(m0_test_json)
        assert ev["split"] == "test" and ev["n_samples"] == 80
        assert len(ev["metrics"]["per_class"]) == 8
        cm = ev["metrics"]["confusion_matrix"]
        assert len(cm) == 8 and all(len(row) == 8 for row in cm)
        assert sum(sum(row) for row in cm) == 80
        return {"split": "test", "n_samples": 80, "macro_f1": ev["metrics"]["macro_f1"],
                "note": "synthetic e2e data only; real data/mlp_dslmf_v1 test split untouched"}

    _record(checks, "e2e/eval_test_synthetic_only", c_evt)

    # ---- eval --which last ----
    m0_last_json = evals / "M0_last_val.json"
    p_evl = _run_cli(
        [py, script, "eval", "--run-dir", str(m0_dir), "--which", "last", "--split", "val", "--device", "cpu",
         "--num-threads", "1", "--out", str(m0_last_json)],
        logs / "eval_m0_last.log",
    )

    def c_evl() -> dict[str, Any]:
        assert p_evl.returncode == 0, f"eval last rc={p_evl.returncode}: {(p_evl.stderr or '')[-800:]}"
        ev = _load_json_file(m0_last_json)
        mt = _load_json_file(m0_dir / "metrics.json")
        assert ev["which"] == "last" and Path(ev["checkpoint"]).name == "last_model.pth"
        assert ev["checkpoint_epoch"] == epochs
        for k in ("accuracy", "macro_f1", "loss"):
            assert abs(float(ev["metrics"][k]) - float(mt["last_val"][k])) <= 1e-4, f"eval last {k} mismatch"
        return {"which": "last", "checkpoint_epoch": ev["checkpoint_epoch"], "metrics_macro_f1": ev["metrics"]["macro_f1"]}

    _record(checks, "e2e/eval_last_checkpoint", c_evl)

    # ---- M1 train + eval val ----
    p_m1 = _run_cli(base + ["--variant", "M1", "--out-dir", str(m1_dir)], logs / "m1_train.log")

    def c_m1() -> dict[str, Any]:
        assert p_m1.returncode == 0, f"M1 train rc={p_m1.returncode}: {(p_m1.stderr or '')[-800:]}"
        detail = _verify_run_dir(m1_dir, "M1", epochs, 4009)
        rc = _load_json_file(m1_dir / "run_config.json")
        mc = rc["model_config"]
        assert mc["attention_bias"] == "conf" and int(mc["attn_dim"]) == 32 and int(mc["hidden_dim"]) == 64
        assert mc["use_joint_embedding"] is False
        assert int(mc["conf_index"]) == 2 and int(mc["mask_index"]) == 3
        detail["model_config"] = {k: mc.get(k) for k in (
            "variant", "attn_dim", "hidden_dim", "attention_bias", "use_joint_embedding",
            "reliability_eps", "conf_index", "mask_index")}
        return detail

    _record(checks, "e2e/m1_train_artifacts", c_m1)

    m1_val_json = evals / "M1_val.json"
    p_m1ev = _run_cli(
        [py, script, "eval", "--run-dir", str(m1_dir), "--split", "val", "--device", "cpu",
         "--num-threads", "1", "--out", str(m1_val_json)],
        logs / "eval_m1_val.log",
    )

    def c_m1ev() -> dict[str, Any]:
        assert p_m1ev.returncode == 0, f"M1 eval val rc={p_m1ev.returncode}: {(p_m1ev.stderr or '')[-800:]}"
        ev = _load_json_file(m1_val_json)
        mt = _load_json_file(m1_dir / "metrics.json")
        assert ev["split"] == "val" and ev["variant"] == "M1" and ev["n_samples"] == 80
        assert ev["checkpoint_epoch"] == mt["best_epoch"]
        for k in ("accuracy", "macro_f1", "loss"):
            assert abs(float(ev["metrics"][k]) - float(mt["best_val"][k])) <= 1e-4, f"M1 eval {k} mismatch"
        assert len(ev["metrics"]["per_class"]) == 8
        return {"split": "val", "variant": "M1", "n_samples": 80, "checkpoint_epoch": ev["checkpoint_epoch"],
                "metrics_macro_f1": ev["metrics"]["macro_f1"]}

    _record(checks, "e2e/m1_eval_val_matches_best", c_m1ev)

    artifacts = {
        "e2e_dir": str(e2e_dir),
        "synthetic_data_dir": str(data_dir),
        "run_dirs": {"M0": str(m0_dir), "M0_repeat": str(m0_repeat), "M1": str(m1_dir)},
        "eval_dir": str(evals),
        "logs_dir": str(logs),
    }
    return {
        "status": "passed" if all(c["passed"] for c in checks) else "failed",
        "checks": checks,
        "dataset": ds,
        "artifacts": artifacts,
        "note": "synthetic smoke-only dataset; eval --split test here touches the synthetic test split only, never data/mlp_dslmf_v1 test.",
    }


# ===========================================================================
# main
# ===========================================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MLP smoke tests (synthetic, GPU microbenchmark, optional real 1-batch, optional --e2e on synthetic data)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N (default: auto)")
    ap.add_argument("--data-dir", default=str(T.DEFAULT_DATA_DIR), help="real dataset dir; skipped if incomplete")
    ap.add_argument("--out-dir", default=str(HERE / "smoke"), help="report/artifact output dir")
    ap.add_argument("--num-threads", type=int, default=4, help="torch.set_num_threads for main process (0 = leave default)")
    ap.add_argument("--e2e", action="store_true", help="also run train_mlp.py CLI end-to-end on a small synthetic dataset")
    ap.add_argument("--e2e-epochs", type=int, default=2, help="epochs for the synthetic e2e train runs (default 2; smoke only)")
    ap.add_argument("--skip-real", action="store_true", help="skip the real-data one-batch one-step check")
    ap.add_argument("--skip-gpu", action="store_true", help="skip the CUDA microbenchmark")
    ap.add_argument("--gpu-batch", type=int, default=256)
    ap.add_argument("--gpu-iters", type=int, default=20)
    ap.add_argument("--gpu-train-iters", type=int, default=10)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if int(args.num_threads) > 0:
        torch.set_num_threads(int(args.num_threads))
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = T.resolve_device(args.device)
    print(f"[smoke] torch={torch.__version__} cuda_available={torch.cuda.is_available()} device={device} out_dir={out_dir}", flush=True)
    checks: list[dict[str, Any]] = []

    _record(checks, "param_counts_and_architecture", check_param_counts_and_architecture)
    _record(checks, "synthetic_forward_backward", lambda: check_forward_backward(device))
    _record(checks, "eval_softmax_contract", check_eval_softmax_contract)
    _record(checks, "m1_masking_all_invalid_ablation", check_m1_masking)
    _record(checks, "checkpoint_roundtrip", lambda: check_checkpoint_roundtrip(out_dir))
    _record(checks, "determinism_cpu", check_determinism)
    _record(checks, "cli_help", check_cli_help)

    # ---- GPU microbenchmark (optional) ----
    gpu_section: dict[str, Any] = {"status": "skipped"}
    if args.skip_gpu:
        gpu_section["reason"] = "--skip-gpu"
        print("[SKIP] gpu_microbenchmark: --skip-gpu", flush=True)
    elif device.type != "cuda":
        gpu_section["reason"] = f"device={device} is not cuda"
        print(f"[SKIP] gpu_microbenchmark: {gpu_section['reason']}", flush=True)
    else:
        gpu_holder: dict[str, Any] = {}

        def _gpu_fn() -> dict[str, Any]:
            res = run_gpu_benchmark(out_dir, batch_size=int(args.gpu_batch), fwd_iters=int(args.gpu_iters),
                                    train_iters=int(args.gpu_train_iters))
            gpu_holder["res"] = res
            return {"device_name": res["device_name"], "batch_size": res["batch_size"],
                    "variants": {k: {"params": v["params"], "eval_batch_ms": v["eval_batch_ms"],
                                      "train_step_ms": v["train_step_ms"],
                                      "train_peak_memory_allocated_bytes": v["train_peak_memory_allocated_bytes"]}
                                  for k, v in res["variants"].items()}}

        _record(checks, "gpu_microbenchmark", _gpu_fn)
        gpu_section = gpu_holder.get("res", {"status": "failed", "error": checks[-1].get("error")})

    # ---- real data: one batch, one step (only if the dataset exists) ----
    data_dir = Path(args.data_dir).expanduser().resolve()
    real_required = ("features.npy", "labels.npy", "splits.json", "dataset_meta.json")
    real_complete = all((data_dir / name).is_file() for name in real_required)
    real_section: dict[str, Any] = {"status": "skipped"}
    if args.skip_real:
        real_section["reason"] = "--skip-real"
        print("[SKIP] real_data_one_batch_one_step: --skip-real", flush=True)
    elif not real_complete:
        missing = [name for name in real_required if not (data_dir / name).is_file()]
        real_section["reason"] = f"real dataset not complete under {data_dir}: missing {missing}"
        print(f"[SKIP] real_data_one_batch_one_step: {real_section['reason']}", flush=True)
    else:
        real_holder: dict[str, Any] = {}

        def _real_fn() -> dict[str, Any]:
            res = check_real_data(data_dir, device)
            real_holder["res"] = res
            assert res["status"] == "ran", res.get("reason", "real data check did not run")
            return {k: v for k, v in res.items() if k not in ("train_profile", "split_checks")}

        _record(checks, "real_data_one_batch_one_step", _real_fn)
        real_section = real_holder.get("res", {"status": "failed", "error": checks[-1].get("error")})

    # ---- optional e2e on synthetic data via the real train_mlp.py CLI ----
    e2e_section: dict[str, Any] = {"status": "skipped", "reason": "--e2e not passed"}
    if args.e2e:
        try:
            e2e_res = run_e2e(out_dir, epochs=int(args.e2e_epochs))
            e2e_checks = e2e_res.pop("checks", [])
            checks.extend(e2e_checks)
            e2e_section = e2e_res
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": "e2e/setup_or_runner", "passed": False,
                           "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            e2e_section = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[FAIL] e2e runner: {type(exc).__name__}: {exc}", flush=True)
    else:
        print("[SKIP] e2e: pass --e2e to run the synthetic CLI end-to-end test", flush=True)

    failed = [c for c in checks if not c.get("passed")]
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        env["gpu_name"] = torch.cuda.get_device_name(0)
    report: dict[str, Any] = {
        "format": "mlp-smoke-v1",
        "generated_utc": utc_now(),
        "status": "passed" if not failed else "failed",
        "n_checks": len(checks),
        "n_passed": len(checks) - len(failed),
        "failed_checks": [c["name"] for c in failed],
        "device": str(device),
        "environment": env,
        "params": _counts(),
        "real_data": real_section,
        "gpu_benchmark": gpu_section,
        "e2e": e2e_section,
        "checks": checks,
        "notes": [
            "smoke only: no formal multi-epoch training on data/mlp_dslmf_v1 was performed",
            "real-data check (if ran): one train batch, one forward/backward + one AdamW step; no val/test evaluation",
            "--e2e uses a synthetic dataset under <out-dir>/e2e; its eval --split test reads only the synthetic test split",
            "data/mlp_dslmf_v1 test split is never read by this smoke",
        ],
    }
    report_path = out_dir / REPORT_NAME
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(report), fh, ensure_ascii=False, indent=2)
    print(f"[smoke] status={report['status']} passed={report['n_passed']}/{report['n_checks']} report={report_path}", flush=True)
    if failed:
        print("[smoke] failed checks: " + ", ".join(c["name"] for c in failed), flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
