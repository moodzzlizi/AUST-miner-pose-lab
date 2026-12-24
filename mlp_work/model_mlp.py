"""MLP 模型定义：M0 基线 MLP 与 M1 置信度门控关节注意力 MLP。

数据契约（由 mlp-data 生成的 data/mlp_dslmf_v1）:
    features: float32 (N, 56)，每行是 14 个关节 × 4 通道，
              index = joint * 4 + channel，
              channel 顺序 = [x_std, y_std, confidence, valid_mask] (T=1, V=14, C=4)。
    labels:   int64 (N,)，取值 0..7，对应 dataset_meta.json 的 class_names。

约定：
  * 两个模型的 ``forward(x)`` 默认返回 **softmax 概率** (B, 8)，满足“softmax 输出”；
    训练/评估需要原始 logits 时用 ``forward_logits(x)``（CE 数值更稳定）。
  * M0: 56 -> 128 -> 64 -> 8，Linear -> BatchNorm1d -> ReLU -> Dropout。
  * M1: 56 reshape 成 (14, 4)，共享关节编码器 4 -> d -> d，
        masked softmax 注意力（只在 valid_mask>0.5 的关节上归一化）；
        注意力 logit = 线性 score + log(confidence + eps) 的相对可靠性偏置
        （attention_bias='none' 时去掉该项，作为消融）；
        聚合向量 d -> 64 -> 8。
  * 全无效 mask 的样本：注意力权重全 0，聚合向量为 0，不产生 NaN。
  * 置信度只用于 M1 的注意力先验；模型只输出 8 类概率，**不计算风险分数**。
    风险/“疑似跌倒”策略由上层系统另行配置，不属于本模块。
  * 本模块不做任何标准化拟合：x_std/y_std 已是数据准备阶段只用 train 统计量
    预标准化的结果，训练/评估均不得重拟合。
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "NUM_JOINTS", "NUM_CHANNELS", "FEATURE_DIM", "NUM_CLASSES",
    "DEFAULT_HIDDEN_DIMS", "DEFAULT_DROPOUT", "DEFAULT_ATTN_DIM",
    "DEFAULT_HIDDEN_DIM", "DEFAULT_RELIABILITY_EPS",
    "BaselineMLP", "GatedJointAttentionMLP", "MODEL_CLASSES",
    "build_model", "count_parameters", "parse_dropout",
    "make_checkpoint_payload", "save_model_checkpoint",
    "load_checkpoint", "model_from_checkpoint",
]

NUM_JOINTS = 14
NUM_CHANNELS = 4
FEATURE_DIM = NUM_JOINTS * NUM_CHANNELS  # 56
NUM_CLASSES = 8
DEFAULT_HIDDEN_DIMS = (128, 64)
DEFAULT_DROPOUT = (0.3, 0.2)  # M0: 两层 hidden 之后; M1: 聚合向量上 / 64 维 hidden 之后
DEFAULT_ATTN_DIM = 32
DEFAULT_HIDDEN_DIM = 64
DEFAULT_RELIABILITY_EPS = 1e-6
DEFAULT_CONF_INDEX = 2
DEFAULT_MASK_INDEX = 3
CHECKPOINT_FORMAT_VERSION = 1


def parse_dropout(value: Any) -> tuple[float, float]:
    """解析 --dropout：'0.3,0.2' 或 '0.3'（单值同时用于两处）或序列。"""
    if value is None:
        return (float(DEFAULT_DROPOUT[0]), float(DEFAULT_DROPOUT[1]))
    if isinstance(value, (int, float)):
        raw: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        text = str(value).replace(";", ",").replace(" ", ",")
        raw = [p for p in text.split(",") if p.strip()]
    vals = [float(p) for p in raw]
    if len(vals) == 1:
        vals = [vals[0], vals[0]]
    if len(vals) != 2:
        raise ValueError(f"dropout expects one value or two comma-separated values, got {value!r}")
    for p in vals:
        if not (0.0 <= p < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {p}")
    return (vals[0], vals[1])


class _ClassifierMixin:
    """共享的公开前向约定：forward 返回 softmax 概率，logits 走 forward_logits。"""

    variant: str

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        logits = self.forward_logits(x)  # type: ignore[attr-defined]
        if return_logits:
            return logits
        return torch.softmax(logits, dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """返回 8 类 softmax 概率，形状 (B, 8)，每行和为 1。"""
        return self.forward(x)

    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        """返回未归一化的 8 类 logits，形状 (B, 8)。"""
        return self.forward_logits(x)  # type: ignore[attr-defined]


class BaselineMLP(_ClassifierMixin, nn.Module):
    """M0 基线：56 -> 128 -> 64 -> 8。

    每层结构为 Linear -> BatchNorm1d -> ReLU -> Dropout，最后线性输出 8 类 logits；
    forward 默认做 softmax。dropout=(p_after_128, p_after_64)，默认 (0.3, 0.2)。
    """

    variant = "M0"

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        num_classes: int = NUM_CLASSES,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        dropout: Sequence[float] | float | str = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        if int(in_dim) != FEATURE_DIM:
            raise ValueError(f"M0 expects in_dim={FEATURE_DIM} (56), got {in_dim}")
        hidden = [int(h) for h in hidden_dims]
        if len(hidden) != 2:
            raise ValueError(f"M0 baseline is fixed to two hidden layers 128->64, got {hidden}")
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.hidden_dims = (hidden[0], hidden[1])
        self.dropout = parse_dropout(dropout)

        self.fc1 = nn.Linear(self.in_dim, self.hidden_dims[0])
        self.bn1 = nn.BatchNorm1d(self.hidden_dims[0])
        self.fc2 = nn.Linear(self.hidden_dims[0], self.hidden_dims[1])
        self.bn2 = nn.BatchNorm1d(self.hidden_dims[1])
        self.head = nn.Linear(self.hidden_dims[1], self.num_classes)
        self.drop1 = nn.Dropout(self.dropout[0])
        self.drop2 = nn.Dropout(self.dropout[1])

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2 or x.shape[1] != self.in_dim:
            raise ValueError(f"M0 expects (B, {self.in_dim}), got {tuple(x.shape)}")
        z = F.relu(self.bn1(self.fc1(x)))
        z = self.drop1(z)
        z = F.relu(self.bn2(self.fc2(z)))
        z = self.drop2(z)
        return self.head(z)

    def model_config(self) -> dict[str, Any]:
        return {
            "variant": "M0",
            "in_dim": self.in_dim,
            "num_classes": self.num_classes,
            "hidden_dims": list(self.hidden_dims),
            "dropout": list(self.dropout),
            "hidden_activation": "relu",
            "batchnorm": True,
            "output": "softmax_probabilities (forward); logits via forward_logits",
        }


class GatedJointAttentionMLP(_ClassifierMixin, nn.Module):
    """M1: 置信度门控关节注意力 MLP。

    输入 (B, 56) -> reshape (B, 14, 4)：
      * valid = channel[valid_mask] > 0.5；无效关节在编码前被清零，不参与表示。
      * 共享关节编码器 Linear(4, d) -> ReLU -> Linear(d, d) -> ReLU，得到 h_v。
      * 可选本关节 index embedding（use_joint_embedding=True 时加到 h_v）。
      * score_v = w^T h_v + b（线性注意力打分）。
      * attention_bias='conf': logit_v += log(conf_v + eps)，仅对有效关节加；
        attention_bias='none': 不加，作为消融。
      * 只在有效关节上做 masked softmax。全无效样本：注意力全 0、聚合向量为 0，
        不产生 NaN（后续为安全常量输出，softmax 仍为合法概率分布）。
      * 聚合向量 (B, d) -> Dropout -> Linear(d, 64) -> BN -> ReLU -> Dropout -> Linear(64, 8)。

    置信度只影响注意力先验，不进入任何“风险分数”计算。
    """

    variant = "M1"

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        num_joints: int = NUM_JOINTS,
        num_channels: int = NUM_CHANNELS,
        num_classes: int = NUM_CLASSES,
        attn_dim: int = DEFAULT_ATTN_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        dropout: Sequence[float] | float | str = DEFAULT_DROPOUT,
        attention_bias: str = "conf",
        reliability_eps: float = DEFAULT_RELIABILITY_EPS,
        use_joint_embedding: bool = False,
        conf_index: int = DEFAULT_CONF_INDEX,
        mask_index: int = DEFAULT_MASK_INDEX,
    ) -> None:
        super().__init__()
        if int(in_dim) != int(num_joints) * int(num_channels):
            raise ValueError(
                f"M1 expects in_dim == num_joints*num_channels, got in_dim={in_dim}, "
                f"num_joints={num_joints}, num_channels={num_channels}"
            )
        if int(num_joints) != NUM_JOINTS or int(num_channels) != NUM_CHANNELS:
            raise ValueError("M1 is fixed to 14 joints x 4 channels = 56")
        if not (0 <= int(conf_index) < int(num_channels)) or not (0 <= int(mask_index) < int(num_channels)):
            raise ValueError("conf_index/mask_index out of range")
        if int(conf_index) == int(mask_index):
            raise ValueError("conf_index and mask_index must differ")
        if attention_bias not in ("conf", "none"):
            raise ValueError(f"attention_bias must be 'conf' or 'none', got {attention_bias!r}")
        if float(reliability_eps) <= 0:
            raise ValueError("reliability_eps must be > 0")
        if int(attn_dim) < 1 or int(hidden_dim) < 1:
            raise ValueError("attn_dim and hidden_dim must be >= 1")

        self.in_dim = int(in_dim)
        self.num_joints = int(num_joints)
        self.num_channels = int(num_channels)
        self.num_classes = int(num_classes)
        self.attn_dim = int(attn_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = parse_dropout(dropout)
        self.attention_bias = str(attention_bias)
        self.reliability_eps = float(reliability_eps)
        self.use_joint_embedding = bool(use_joint_embedding)
        self.conf_index = int(conf_index)
        self.mask_index = int(mask_index)

        # 每个关节 4 维 -> 共享小 MLP -> d 维 token
        self.joint_encoder = nn.Sequential(
            nn.Linear(self.num_channels, self.attn_dim),
            nn.ReLU(),
            nn.Linear(self.attn_dim, self.attn_dim),
            nn.ReLU(),
        )
        if self.use_joint_embedding:
            self.joint_embedding: nn.Embedding | None = nn.Embedding(self.num_joints, self.attn_dim)
            nn.init.normal_(self.joint_embedding.weight, mean=0.0, std=0.02)
        else:
            self.joint_embedding = None
        self.attn_score = nn.Linear(self.attn_dim, 1)

        # 聚合特征 -> 64 -> 8（dropout[0] 作用于聚合向量，dropout[1] 作用于 64 维 hidden）
        self.agg_dropout = nn.Dropout(self.dropout[0])
        self.fc1 = nn.Linear(self.attn_dim, self.hidden_dim)
        self.bn1 = nn.BatchNorm1d(self.hidden_dim)
        self.hidden_dropout = nn.Dropout(self.dropout[1])
        self.head = nn.Linear(self.hidden_dim, self.num_classes)

    # ---- input handling -------------------------------------------------
    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dim() != 2 or x.shape[1] != self.in_dim:
            raise ValueError(f"M1 expects (B, {self.in_dim}), got {tuple(x.shape)}")
        feat = x.reshape(x.shape[0], self.num_joints, self.num_channels)
        conf = feat[..., self.conf_index]
        valid = feat[..., self.mask_index] > 0.5
        return feat, conf, valid

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat, conf, valid = self._split(x)
        # 无效关节在进入编码器前清零：被 mask 的点完全不参与表示（也防止无效 NaN 泄漏）。
        safe_feat = torch.where(valid.unsqueeze(-1), feat, torch.zeros_like(feat))
        h = self.joint_encoder(safe_feat)  # (B, V, d)
        if self.joint_embedding is not None:
            idx = torch.arange(self.num_joints, device=x.device)
            h = h + self.joint_embedding(idx).unsqueeze(0)
        return h, conf, valid

    def _attention(self, h: torch.Tensor, conf: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Masked softmax 权重 (B, V)；无效关节权重恒为 0，全无效行权重全 0。"""
        score = self.attn_score(h).squeeze(-1)  # (B, V) 线性 score
        if self.attention_bias == "conf":
            # 只在有效关节上使用 confidence；无效位置用 0 占位，随后被 masked_fill 覆盖。
            conf_safe = torch.where(valid, conf.clamp(min=0.0, max=1.0), torch.zeros_like(conf))
            score = score + torch.log(conf_safe + self.reliability_eps)
        # 一个足够大的有限负数（避免 -inf * 0 产生 NaN）。
        score = score.masked_fill(~valid, -1e9)
        attn = torch.softmax(score, dim=1)
        attn = attn * valid.to(attn.dtype)
        denom = attn.sum(dim=1, keepdim=True)
        # 全无效样本 denom == 0：权重保持 0（安全 fallback，聚合向量为 0），不产生 NaN。
        attn = attn / denom.clamp_min(1e-12)
        return attn

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """返回 (B, 14) 的归一化注意力权重（无效关节为 0；全无效行为全 0）。"""
        h, conf, valid = self._encode(x)
        return self._attention(h, conf, valid)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        h, conf, valid = self._encode(x)
        attn = self._attention(h, conf, valid)
        agg = torch.bmm(attn.unsqueeze(1), h).squeeze(1)  # (B, d)；全无效时严格为 0
        z = self.agg_dropout(agg)
        z = F.relu(self.bn1(self.fc1(z)))
        z = self.hidden_dropout(z)
        return self.head(z)

    def model_config(self) -> dict[str, Any]:
        return {
            "variant": "M1",
            "in_dim": self.in_dim,
            "num_joints": self.num_joints,
            "num_channels": self.num_channels,
            "num_classes": self.num_classes,
            "attn_dim": self.attn_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": list(self.dropout),
            "attention_bias": self.attention_bias,
            "reliability_eps": self.reliability_eps,
            "use_joint_embedding": self.use_joint_embedding,
            "conf_index": self.conf_index,
            "mask_index": self.mask_index,
            "hidden_activation": "relu",
            "batchnorm": True,
            "output": "softmax_probabilities (forward); logits via forward_logits",
        }


MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "M0": BaselineMLP,
    "M1": GatedJointAttentionMLP,
}


def build_model(variant: str, **kwargs: Any) -> nn.Module:
    """按 variant 构建模型；只接受对应构造函数的参数，未知参数报错。"""
    key = str(variant).strip().upper()
    if key not in MODEL_CLASSES:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(MODEL_CLASSES)}")
    cls = MODEL_CLASSES[key]
    allowed = set(inspect.signature(cls.__init__).parameters) - {"self"}
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise TypeError(f"unsupported arguments for {key}: {unknown}")
    return cls(**kwargs)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """参数量（默认只数 requires_grad=True 的参数）。"""
    return int(sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only)))


# ---------------------------------------------------------------------------
# checkpoint helpers（train_mlp.py / smoke_mlp.py / eval 共用）
# ---------------------------------------------------------------------------
def make_checkpoint_payload(
    model: nn.Module,
    *,
    epoch: int | None = None,
    metrics: Mapping[str, Any] | None = None,
    run_config: Mapping[str, Any] | None = None,
    class_names: Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构造自包含 checkpoint：variant + model_config + state_dict + 训练元信息。"""
    cfg = model.model_config()  # type: ignore[attr-defined]
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "variant": cfg["variant"],
        "model_config": cfg,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "epoch": None if epoch is None else int(epoch),
        "metrics": dict(metrics) if metrics is not None else None,
        "run_config": dict(run_config) if run_config is not None else {},
        "class_names": [str(c) for c in class_names] if class_names is not None else None,
    }
    if extra:
        for k, v in extra.items():
            if k in payload:
                raise ValueError(f"extra key {k!r} would overwrite a standard checkpoint field")
            payload[k] = v
    return payload


def save_model_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    epoch: int | None = None,
    metrics: Mapping[str, Any] | None = None,
    run_config: Mapping[str, Any] | None = None,
    class_names: Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """保存 checkpoint 到 path（父目录自动创建）并返回 payload。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = make_checkpoint_payload(
        model, epoch=epoch, metrics=metrics, run_config=run_config,
        class_names=class_names, extra=extra,
    )
    torch.save(payload, path)
    return payload


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """读取本模块保存的 checkpoint（可信任的本地文件）。"""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload or "model_config" not in payload:
        raise ValueError(f"not a valid MLP checkpoint: {path}")
    return payload


def model_from_checkpoint(
    payload: Mapping[str, Any],
    *,
    strict: bool = True,
) -> nn.Module:
    """根据 checkpoint 的 model_config 重建模型并加载权重（仍在 CPU）。"""
    cfg = dict(payload["model_config"])
    variant = cfg.pop("variant", payload.get("variant"))
    # 以下几项只是描述性元信息，不是构造函数参数。
    for meta_key in ("output", "hidden_activation", "batchnorm", "architecture"):
        cfg.pop(meta_key, None)
    model = build_model(str(variant), **cfg)
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    return model


if __name__ == "__main__":
    # 轻量自检：打印两个变体的参数量与输出形状（不读取真实数据）。
    for variant, extra in (
        ("M0", {}),
        ("M1", {}),
        ("M1", {"use_joint_embedding": True}),
        ("M1", {"attention_bias": "none"}),
    ):
        m = build_model(variant, **extra)
        m.eval()
        x = torch.randn(4, FEATURE_DIM)
        x[:, 3::4] = (x[:, 3::4] > 0).float()
        with torch.no_grad():
            p = m(x)
        print(variant, extra, "params=", count_parameters(m), "out=", tuple(p.shape),
              "sum=", [round(float(s), 6) for s in p.sum(-1)])
