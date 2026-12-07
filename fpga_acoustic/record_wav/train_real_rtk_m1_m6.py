# -*- coding: utf-8 -*-
"""
train_real_rtk_ablation_m1_m6.py

基于真实 RTK 分片数据集训练 CNN-TDOA 的 M1-M6 消融模型。
数据格式与 train_real_rtk_tdoa_cnn.py 保持一致：
    dataset_meta.json
    train_*.npz / val_*.npz / test_*.npz
每个 shard 需包含：
    X_gcc          [N, n_alpha, n_lags]
    y_class        [N]
    y_soft         [N, n_lags]
    y_lag_float    [N]

消融定义
--------
M1  Baseline
    - 标准 PHAT（alpha = 1）
    - hard / one-hot cross entropy

M2  Multi-PHAT
    - 全部 Multi-PHAT 特征
    - hard / one-hot cross entropy

M3  Baseline + Gaussian soft label
    - 标准 PHAT（alpha = 1）
    - Gaussian soft label
    - 无期望时延回归

M4  Baseline + Gaussian soft label + expected-lag regression
    - 标准 PHAT（alpha = 1）
    - Gaussian soft label
    - 期望时延回归 + Smooth L1

M5  Multi-PHAT + Gaussian soft label
    - 全部 Multi-PHAT 特征
    - Gaussian soft label
    - 无期望时延回归

M6  Full model
    - 全部 Multi-PHAT 特征
    - Gaussian soft label
    - 期望时延回归 + Smooth L1

该设计可以分别比较：
    M1 vs M2：hard-label 条件下 Standard PHAT 与 Multi-PHAT
    M3 vs M5：Gaussian soft-label 条件下 Standard PHAT 与 Multi-PHAT
    M4 vs M6：Gaussian + regression 条件下 Standard PHAT 与 Multi-PHAT
    M1 vs M3、M2 vs M5：Gaussian soft label 的贡献
    M3 vs M4、M5 vs M6：expected-lag regression 的贡献

所有 M1-M6 均独立训练，并使用相同随机种子、网络主干、数据划分、优化器、
学习率调度和早停规则。本文最终完整模型为 M6。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Model
# =========================================================
class TDOACNN(nn.Module):
    """与实时 CNN-TDOA runtime 保持相同的网络主体。"""

    def __init__(
        self,
        n_alpha: int,
        n_lags: int,
        base_channels: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_alpha = int(n_alpha)
        self.n_lags = int(n_lags)
        c = int(base_channels)

        self.encoder = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),

            nn.Conv2d(c, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),

            nn.Conv2d(c * 2, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, n_lags))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear((c * 2) * n_lags, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, n_lags),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, n_alpha, n_lags]
        z = self.encoder(x)
        z = self.pool(z)
        return self.head(z)


# =========================================================
# Ablation definitions
# =========================================================
@dataclass(frozen=True)
class AblationConfig:
    name: str
    description: str
    use_multi_phat: bool
    use_soft_label: bool
    use_expected_regression: bool


ABLATIONS: Dict[str, AblationConfig] = {
    "M1": AblationConfig(
        name="M1",
        description="Baseline: standard PHAT only + hard CE",
        use_multi_phat=False,
        use_soft_label=False,
        use_expected_regression=False,
    ),
    "M2": AblationConfig(
        name="M2",
        description="Multi-PHAT + hard CE",
        use_multi_phat=True,
        use_soft_label=False,
        use_expected_regression=False,
    ),
    "M3": AblationConfig(
        name="M3",
        description="Standard PHAT + Gaussian soft label",
        use_multi_phat=False,
        use_soft_label=True,
        use_expected_regression=False,
    ),
    "M4": AblationConfig(
        name="M4",
        description="Standard PHAT + Gaussian soft label + expected-lag Smooth L1 regression",
        use_multi_phat=False,
        use_soft_label=True,
        use_expected_regression=True,
    ),
    "M5": AblationConfig(
        name="M5",
        description="Multi-PHAT + Gaussian soft label",
        use_multi_phat=True,
        use_soft_label=True,
        use_expected_regression=False,
    ),
    "M6": AblationConfig(
        name="M6",
        description="Full model: Multi-PHAT + Gaussian soft label + expected-lag Smooth L1 regression",
        use_multi_phat=True,
        use_soft_label=True,
        use_expected_regression=True,
    ),
}


# =========================================================
# Dataset helpers
# =========================================================
def list_shards(data_dir: Path, split: str) -> List[Path]:
    return sorted(data_dir.glob(f"{split}_*.npz"))


def load_dataset_meta(data_dir: Path) -> Dict:
    path = data_dir / "dataset_meta.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset metadata: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def inspect_shards(shards: List[Path]) -> Tuple[int, int, int]:
    if not shards:
        raise ValueError("No shards were found.")
    total = 0
    shape = None
    required = {"X_gcc", "y_class", "y_soft", "y_lag_float"}

    for path in shards:
        with np.load(path, allow_pickle=False) as d:
            missing = required.difference(d.files)
            if missing:
                raise KeyError(f"{path} missing keys: {sorted(missing)}")
            x_shape = tuple(d["X_gcc"].shape)
            if len(x_shape) != 3:
                raise ValueError(
                    f"{path}: X_gcc must have shape [N,n_alpha,n_lags], got {x_shape}"
                )
            if shape is None:
                shape = x_shape[1:]
            elif shape != x_shape[1:]:
                raise ValueError(
                    f"{path}: inconsistent feature shape {x_shape[1:]}, expected {shape}"
                )
            total += int(x_shape[0])

    return total, int(shape[0]), int(shape[1])


def load_shard_arrays(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {
            "X_gcc": d["X_gcc"],
            "y_class": d["y_class"],
            "y_soft": d["y_soft"],
            "y_lag_float": d["y_lag_float"],
        }


def load_shard_cache(shards: Sequence[Path]) -> Dict[Path, Dict[str, np.ndarray]]:
    cache: Dict[Path, Dict[str, np.ndarray]] = {}
    total = 0
    for path in shards:
        cache[path] = load_shard_arrays(path)
        total += int(len(cache[path]["y_class"]))
        print(f"[CACHE] {path.name} | accumulated={total}", flush=True)
    return cache


def find_standard_phat_index(alpha_list: np.ndarray, target: float = 1.0) -> int:
    idx = int(np.argmin(np.abs(alpha_list - target)))
    diff = float(abs(alpha_list[idx] - target))
    if diff > 1e-6:
        raise ValueError(
            f"M1 requires standard PHAT alpha=1.0, but alpha_list={alpha_list.tolist()} "
            f"and closest value is {float(alpha_list[idx]):.8f}."
        )
    return idx


def select_alpha_channels(x: np.ndarray, alpha_indices: np.ndarray) -> np.ndarray:
    # x: [N, n_alpha, n_lags]
    return x[:, alpha_indices, :]


def fit_normalization(
    train_shards: List[Path],
    alpha_indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    total = 0
    sum_x = None
    sum_x2 = None

    for path in train_shards:
        with np.load(path, allow_pickle=False) as d:
            x = select_alpha_channels(d["X_gcc"].astype(np.float64), alpha_indices)

        if sum_x is None:
            sum_x = np.zeros(x.shape[1:], dtype=np.float64)
            sum_x2 = np.zeros(x.shape[1:], dtype=np.float64)

        sum_x += np.sum(x, axis=0)
        sum_x2 += np.sum(x * x, axis=0)
        total += int(x.shape[0])

    if total <= 0:
        raise ValueError("Training shards contain no samples.")

    mu = sum_x / total
    var = np.maximum(sum_x2 / total - mu * mu, 0.0)
    sd = np.sqrt(var)
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def make_batch(
    arrays: Dict[str, np.ndarray],
    idx: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    alpha_indices: np.ndarray,
    soft_sigma_samples: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = select_alpha_channels(arrays["X_gcc"][idx].astype(np.float32), alpha_indices)
    xb = ((x - mu) / sd).astype(np.float32)
    lag_float = arrays["y_lag_float"][idx].astype(np.float32)
    if soft_sigma_samples is None:
        y_soft = arrays["y_soft"][idx].astype(np.float32)
    else:
        if soft_sigma_samples <= 0:
            raise ValueError("soft_sigma_samples must be positive")
        lag_grid = np.arange(x.shape[-1], dtype=np.float32) - (x.shape[-1] // 2)
        y_soft = np.exp(-0.5 * ((lag_grid[None, :] - lag_float[:, None]) / soft_sigma_samples) ** 2)
        y_soft /= y_soft.sum(axis=1, keepdims=True)
        y_soft = y_soft.astype(np.float16).astype(np.float32)  # match stored-label precision
    return (
        torch.from_numpy(xb[:, None, :, :]),
        torch.from_numpy(arrays["y_class"][idx].astype(np.int64)),
        torch.from_numpy(y_soft),
        torch.from_numpy(lag_float),
    )


def iter_batches(
    shards: List[Path],
    batch_size: int,
    mu: np.ndarray,
    sd: np.ndarray,
    alpha_indices: np.ndarray,
    shuffle: bool,
    seed: int,
    batch_mode: str = "sequential",
    shard_cache: Optional[Dict[Path, Dict[str, np.ndarray]]] = None,
    soft_sigma_samples: Optional[float] = None,
) -> Iterable[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    ordered_shards = list(shards)
    if shuffle:
        rng.shuffle(ordered_shards)

    if shuffle and batch_mode == "interleaved":
        if shard_cache is None:
            shard_cache = load_shard_cache(ordered_shards)
        batch_refs = []
        for path in ordered_shards:
            arrays = shard_cache[path]
            indices = np.arange(len(arrays["y_class"]))
            rng.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                batch_refs.append((path, indices[start : start + batch_size]))
        rng.shuffle(batch_refs)
        for path, idx in batch_refs:
            yield make_batch(
                shard_cache[path], idx, mu, sd, alpha_indices, soft_sigma_samples
            )
        return

    for path in ordered_shards:
        arrays = shard_cache[path] if shard_cache is not None else load_shard_arrays(path)
        indices = np.arange(len(arrays["y_class"]))
        if shuffle:
            rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            idx = indices[start : start + batch_size]
            yield make_batch(arrays, idx, mu, sd, alpha_indices, soft_sigma_samples)


# =========================================================
# Loss / metrics
# =========================================================
def compute_train_loss(
    cfg: AblationConfig,
    logits: torch.Tensor,
    y_class: torch.Tensor,
    y_soft: torch.Tensor,
    y_lag_float: torch.Tensor,
    lag_grid: torch.Tensor,
    expected_loss_weight: float,
    expected_huber_beta: float,
) -> torch.Tensor:
    # M1/M2: hard CE; M3-M6: Gaussian soft-label CE.
    if cfg.use_soft_label:
        loss_per_sample = -(y_soft * torch.log_softmax(logits, dim=1)).sum(dim=1)
    else:
        loss_per_sample = F.cross_entropy(logits, y_class, reduction="none")

    # M4/M6: expected-lag regression + Smooth L1.
    if cfg.use_expected_regression:
        prob = torch.softmax(logits, dim=1)
        pred_expected = torch.sum(prob * lag_grid[None, :], dim=1)
        regression = F.smooth_l1_loss(
            pred_expected,
            y_lag_float,
            reduction="none",
            beta=float(expected_huber_beta),
        )
        loss_per_sample = (
            loss_per_sample + float(expected_loss_weight) * regression
        )

    return loss_per_sample.mean()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    shards: List[Path],
    batch_size: int,
    mu: np.ndarray,
    sd: np.ndarray,
    alpha_indices: np.ndarray,
    lag_grid: np.ndarray,
    device: torch.device,
    soft_sigma_samples: Optional[float] = None,
) -> Dict:
    if not shards:
        return {"num_samples": 0}

    model.eval()
    lag_grid_t = torch.tensor(lag_grid, dtype=torch.float32, device=device)

    hard_ce_sum = 0.0
    soft_ce_sum = 0.0
    total = 0
    argmax_errors = []
    expected_errors = []

    for xb, y_class, y_soft, y_lag_float in iter_batches(
        shards,
        batch_size,
        mu,
        sd,
        alpha_indices,
        shuffle=False,
        seed=0,
        soft_sigma_samples=soft_sigma_samples,
    ):
        xb = xb.to(device, non_blocking=True)
        y_class = y_class.to(device, non_blocking=True)
        y_soft = y_soft.to(device, non_blocking=True)
        y_lag_float = y_lag_float.to(device, non_blocking=True)

        logits = model(xb)
        logp = torch.log_softmax(logits, dim=1)
        prob = torch.softmax(logits, dim=1)

        hard_ce = F.cross_entropy(logits, y_class, reduction="none")
        soft_ce = -(y_soft * logp).sum(dim=1)

        pred_argmax = lag_grid_t[torch.argmax(logits, dim=1)]
        pred_expected = torch.sum(prob * lag_grid_t[None, :], dim=1)

        argmax_errors.append(torch.abs(pred_argmax - y_lag_float).cpu().numpy())
        expected_errors.append(torch.abs(pred_expected - y_lag_float).cpu().numpy())
        hard_ce_sum += float(hard_ce.sum().item())
        soft_ce_sum += float(soft_ce.sum().item())
        total += int(xb.size(0))

    argmax_err = np.concatenate(argmax_errors)
    expected_err = np.concatenate(expected_errors)

    return {
        "num_samples": int(total),
        "hard_ce": float(hard_ce_sum / max(total, 1)),
        "soft_ce": float(soft_ce_sum / max(total, 1)),
        "mae_argmax_samples": float(np.mean(argmax_err)),
        "rmse_argmax_samples": float(np.sqrt(np.mean(argmax_err ** 2))),
        "p95_argmax_samples": float(np.percentile(argmax_err, 95)),
        "median_argmax_samples": float(np.median(argmax_err)),
        "mae_expected_samples": float(np.mean(expected_err)),
        "rmse_expected_samples": float(np.sqrt(np.mean(expected_err ** 2))),
        "p95_expected_samples": float(np.percentile(expected_err, 95)),
        "median_expected_samples": float(np.median(expected_err)),
        "acc_argmax_le_0_5": float(np.mean(argmax_err <= 0.5)),
        "acc_argmax_le_1": float(np.mean(argmax_err <= 1.0)),
        "acc_argmax_le_2": float(np.mean(argmax_err <= 2.0)),
    }


@torch.no_grad()
def recalibrate_batchnorm(
    model: nn.Module,
    shards: List[Path],
    batch_size: int,
    mu: np.ndarray,
    sd: np.ndarray,
    alpha_indices: np.ndarray,
    device: torch.device,
    seed: int,
    shard_cache: Dict[Path, Dict[str, np.ndarray]],
    max_batches: int,
) -> int:
    bn_layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bn_layers or max_batches == 0:
        return 0

    model.train()
    for layer in bn_layers:
        layer.reset_running_stats()
        layer.momentum = None
    for layer in model.modules():
        if isinstance(layer, nn.modules.dropout._DropoutNd):
            layer.eval()

    used_batches = 0
    for xb, _, _, _ in iter_batches(
        shards,
        batch_size,
        mu,
        sd,
        alpha_indices,
        shuffle=True,
        seed=seed,
        batch_mode="interleaved",
        shard_cache=shard_cache,
    ):
        if max_batches > 0 and used_batches >= max_batches:
            break
        model(xb.to(device, non_blocking=True))
        used_batches += 1

    for layer in bn_layers:
        layer.momentum = 0.1
    model.eval()
    return used_batches


# =========================================================
# Utilities
# =========================================================
def save_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_alpha_indices(
    cfg: AblationConfig,
    alpha_list: np.ndarray,
) -> np.ndarray:
    if cfg.use_multi_phat:
        return np.arange(len(alpha_list), dtype=np.int64)
    standard_idx = find_standard_phat_index(alpha_list, target=1.0)
    return np.asarray([standard_idx], dtype=np.int64)


def checkpoint_payload(
    model: nn.Module,
    cfg: AblationConfig,
    n_alpha: int,
    n_lags: int,
    base_channels: int,
    dropout: float,
    selected_alpha_list: np.ndarray,
    alpha_indices: np.ndarray,
    lag_grid: np.ndarray,
    max_lag: int,
    args: argparse.Namespace,
    best_epoch: int,
    dataset_soft_sigma_samples: float,
) -> Dict:
    return {
        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "n_alpha": int(n_alpha),
        "n_lags": int(n_lags),
        "base_channels": int(base_channels),
        "dropout": float(dropout),
        "alpha_list": selected_alpha_list.astype(float).tolist(),
        "alpha_indices_in_dataset": alpha_indices.astype(int).tolist(),
        "lag_grid": lag_grid.astype(float).tolist(),
        "max_lag": int(max_lag),
        "ablation": asdict(cfg),
        "training_expected_loss_weight": float(args.expected_loss_weight if cfg.use_expected_regression else 0.0),
        "training_expected_huber_beta": float(args.expected_huber_beta),
        "training_early_stop_metric": str(args.early_stop_metric),
        "training_best_epoch": int(best_epoch),
        "training_batch_mode": str(args.train_batch_mode),
        "training_bn_recalibration_batches": int(args.bn_recalibration_batches),
        "training_seed": int(args.seed),
        "training_soft_sigma_samples": float(
            args.soft_sigma_samples if args.soft_sigma_samples is not None
            else dataset_soft_sigma_samples
        ),
    }


# =========================================================
# Train one CNN ablation
# =========================================================
def train_one_model(
    cfg: AblationConfig,
    args: argparse.Namespace,
    meta: Dict,
    train_shards: List[Path],
    val_shards: List[Path],
    test_shards: List[Path],
    alpha_list: np.ndarray,
    lag_grid: np.ndarray,
    train_cache: Optional[Dict[Path, Dict[str, np.ndarray]]],
    device: torch.device,
) -> Dict:
    # Same seed for every model: isolate module differences as much as possible.
    set_seed(args.seed)

    model_dir = Path(args.out_dir) / cfg.name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "tdoa_cnn.pt"
    norm_path = model_dir / "tdoa_cnn_norm.npz"
    report_path = model_dir / "tdoa_cnn_report.json"

    alpha_indices = select_alpha_indices(cfg, alpha_list)
    selected_alpha_list = alpha_list[alpha_indices]
    n_alpha_model = int(len(alpha_indices))
    n_lags = int(len(lag_grid))

    print("\n" + "=" * 88)
    print(f"Training {cfg.name}: {cfg.description}")
    print(f"Selected alpha values: {selected_alpha_list.tolist()}")
    print("=" * 88)

    mu, sd = fit_normalization(train_shards, alpha_indices)

    np.savez_compressed(
        norm_path,
        mu=mu,
        sd=sd,
        n_alpha=np.int64(n_alpha_model),
        n_lags=np.int64(n_lags),
        alpha_list=selected_alpha_list,
        alpha_indices_in_dataset=alpha_indices,
        lag_grid=lag_grid,
        use_multi_phat=np.bool_(cfg.use_multi_phat),
        use_soft_label=np.bool_(cfg.use_soft_label),
        use_expected_regression=np.bool_(cfg.use_expected_regression),
    )

    model = TDOACNN(
        n_alpha=n_alpha_model,
        n_lags=n_lags,
        base_channels=args.base_channels,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
    )

    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    lag_grid_t = torch.tensor(lag_grid, dtype=torch.float32, device=device)

    best_val_mae = float("inf")
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0
    history = []

    # Optional BN recalibration before epoch 0 evaluation
    initial_bn_batches = 0
    if args.bn_recalibration_batches != 0:
        if train_cache is None:
            raise RuntimeError("BN recalibration requires train cache.")
        initial_bn_batches = recalibrate_batchnorm(
            model,
            train_shards,
            args.batch_size,
            mu,
            sd,
            alpha_indices,
            device,
            seed=args.seed,
            shard_cache=train_cache,
            max_batches=args.bn_recalibration_batches,
        )

    initial_val = evaluate(
        model,
        val_shards,
        args.batch_size,
        mu,
        sd,
        alpha_indices,
        lag_grid,
        device,
        soft_sigma_samples=args.soft_sigma_samples,
    )
    history.append(
        {
            "epoch": 0,
            "phase": "untrained_baseline",
            "lr": float(args.lr),
            "train_loss": None,
            "bn_recalibration_batches": int(initial_bn_batches),
            "val": initial_val,
        }
    )
    print(
        f"Epoch 000 | val_mae_argmax={initial_val['mae_argmax_samples']:.4f} | "
        f"val_mae_expected={initial_val['mae_expected_samples']:.4f}"
    )

    num_train = sum(len(train_cache[p]["y_class"]) if train_cache is not None else len(load_shard_arrays(p)["y_class"]) for p in train_shards)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_lr = float(optimizer.param_groups[0]["lr"])
        train_loss_sum = 0.0
        train_count = 0
        batch_count = 0
        total_batches = int(math.ceil(num_train / max(args.batch_size, 1)))

        print(f"[{cfg.name}] TRAIN epoch={epoch:03d}/{args.epochs:03d} | batches~{total_batches}")

        for xb, y_class, y_soft, y_lag_float in iter_batches(
            train_shards,
            args.batch_size,
            mu,
            sd,
            alpha_indices,
            shuffle=True,
            seed=args.seed + epoch,
            batch_mode=args.train_batch_mode,
            shard_cache=train_cache,
            soft_sigma_samples=args.soft_sigma_samples,
        ):
            xb = xb.to(device, non_blocking=True)
            y_class = y_class.to(device, non_blocking=True)
            y_soft = y_soft.to(device, non_blocking=True)
            y_lag_float = y_lag_float.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(xb)
                loss = compute_train_loss(
                    cfg,
                    logits,
                    y_class,
                    y_soft,
                    y_lag_float,
                    lag_grid_t,
                    expected_loss_weight=args.expected_loss_weight,
                    expected_huber_beta=args.expected_huber_beta,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += float(loss.item()) * int(xb.size(0))
            train_count += int(xb.size(0))
            batch_count += 1

            if args.log_interval > 0 and batch_count % args.log_interval == 0:
                print(
                    f"    [{cfg.name}] batch={batch_count:04d} | "
                    f"samples={train_count}/{num_train} | "
                    f"running_loss={train_loss_sum / max(train_count, 1):.5f}"
                )

        bn_batches = 0
        if args.bn_recalibration_batches != 0:
            if train_cache is None:
                raise RuntimeError("BN recalibration requires train cache.")
            bn_batches = recalibrate_batchnorm(
                model,
                train_shards,
                args.batch_size,
                mu,
                sd,
                alpha_indices,
                device,
                seed=args.seed + 100000 + epoch,
                shard_cache=train_cache,
                max_batches=args.bn_recalibration_batches,
            )

        val = evaluate(
            model,
            val_shards,
            args.batch_size,
            mu,
            sd,
            alpha_indices,
            lag_grid,
            device,
            soft_sigma_samples=args.soft_sigma_samples,
        )
        train_loss = float(train_loss_sum / max(train_count, 1))
        history.append(
            {
                "epoch": int(epoch),
                "phase": "train",
                "lr": epoch_lr,
                "train_loss": train_loss,
                "bn_recalibration_batches": int(bn_batches),
                "val": val,
            }
        )

        print(
            f"[{cfg.name}] Epoch {epoch:03d} | train_loss={train_loss:.5f} | "
            f"val_argmax_MAE={val['mae_argmax_samples']:.4f} | "
            f"val_expected_MAE={val['mae_expected_samples']:.4f} | "
            f"val_expected_RMSE={val['rmse_expected_samples']:.4f}"
        )

        scheduler.step()

        if args.early_stop_metric == "expected":
            val_mae = float(val["mae_expected_samples"])
        else:
            val_mae = float(val["mae_argmax_samples"])

        if val_mae < best_val_mae - float(args.early_stop_min_delta):
            best_val_mae = val_mae
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            # Save immediately
            temp_model = TDOACNN(
                n_alpha=n_alpha_model,
                n_lags=n_lags,
                base_channels=args.base_channels,
                dropout=args.dropout,
            )
            temp_model.load_state_dict(best_state)
            torch.save(
                checkpoint_payload(
                    temp_model,
                    cfg,
                    n_alpha_model,
                    n_lags,
                    args.base_channels,
                    args.dropout,
                    selected_alpha_list,
                    alpha_indices,
                    lag_grid,
                    int(meta["max_lag"]),
                    args,
                    best_epoch,
                    float(meta["soft_sigma_samples"]),
                ),
                model_path,
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        save_json(
            report_path,
            {
                "status": "training",
                "ablation": asdict(cfg),
                "best_val_mae_samples": float(best_val_mae),
                "best_val_metric": str(args.early_stop_metric),
                "best_epoch": best_epoch,
                "history": history,
            },
        )

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"[{cfg.name}] Early stopping at epoch {epoch}")
            break

    if best_state is None or best_epoch is None:
        raise RuntimeError(f"{cfg.name}: training did not produce a checkpoint.")

    model.load_state_dict(best_state)
    test = evaluate(
        model,
        test_shards,
        args.batch_size,
        mu,
        sd,
        alpha_indices,
        lag_grid,
        device,
        soft_sigma_samples=args.soft_sigma_samples,
    )

    report = {
        "status": "complete",
        "ablation": asdict(cfg),
        "data_dir": str(args.data_dir),
        "model": str(model_path),
        "norm": str(norm_path),
        "selected_alpha_list": selected_alpha_list.astype(float).tolist(),
        "alpha_indices_in_dataset": alpha_indices.astype(int).tolist(),
        "best_val_mae_samples": float(best_val_mae),
        "best_val_metric": str(args.early_stop_metric),
        "best_epoch": int(best_epoch),
        "test": test,
        "args": vars(args),
        "history": history,
    }
    save_json(report_path, report)

    print(f"[{cfg.name}] model  : {model_path}")
    print(f"[{cfg.name}] norm   : {norm_path}")
    print(f"[{cfg.name}] report : {report_path}")
    print(f"[{cfg.name}] test   : {test}")

    return report


# =========================================================
# Summary
# =========================================================
def write_summary_csv(out_dir: Path, reports: Dict[str, Dict],
                      configs: Optional[Dict[str, AblationConfig]] = None) -> Path:
    configs = ABLATIONS if configs is None else configs
    path = out_dir / "ablation_training_summary.csv"
    fields = [
        "Model",
        "PHATInput",
        "MultiPHAT",
        "SoftLabel",
        "ExpectedRegression",
        "BestEpoch",
        "Test_MAE_Argmax_samples",
        "Test_RMSE_Argmax_samples",
        "Test_P95_Argmax_samples",
        "Test_MAE_Expected_samples",
        "Test_RMSE_Expected_samples",
        "Test_P95_Expected_samples",
    ]

    rows = []
    for name, cfg in configs.items():
        rep = reports.get(name, {})
        test = rep.get("test", {})
        best_epoch = rep.get("best_epoch")
        rows.append(
            {
                "Model": name,
                "PHATInput": "Multi-PHAT" if cfg.use_multi_phat else "Standard PHAT",
                "MultiPHAT": int(cfg.use_multi_phat),
                "SoftLabel": int(cfg.use_soft_label),
                "ExpectedRegression": int(cfg.use_expected_regression),
                "BestEpoch": best_epoch,
                "Test_MAE_Argmax_samples": test.get("mae_argmax_samples", ""),
                "Test_RMSE_Argmax_samples": test.get("rmse_argmax_samples", ""),
                "Test_P95_Argmax_samples": test.get("p95_argmax_samples", ""),
                "Test_MAE_Expected_samples": test.get("mae_expected_samples", ""),
                "Test_RMSE_Expected_samples": test.get("rmse_expected_samples", ""),
                "Test_P95_Expected_samples": test.get("p95_expected_samples", ""),
            }
        )

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


# =========================================================
# Main
# =========================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train M1-M6 ablation models from real RTK sharded CNN-TDOA dataset"
    )
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument(
        "--fixed_flight_ablation", action="store_true",
        help="Prepare/use D1 fixed, D2 flight and equal-size D4 mixed datasets; train M6 on each.",
    )
    ap.add_argument(
        "--hyperparam_sensitivity", action="store_true",
        help="Train six one-factor M6 variants: PHAT step, Gaussian sigma, regression lambda.",
    )
    ap.add_argument("--sensitivity_groups", type=str, default="all",
                    help="In sensitivity mode, comma-separated subset of group IDs; default: all six.")
    ap.add_argument(
        "--ablation_data_root", type=str, default=None,
        help="D1/D2/D4 dataset directory (default: fixed_flight_ablation_main beside this script).",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=["M1", "M2", "M3", "M4", "M5", "M6"],
        choices=["M1", "M2", "M3", "M4", "M5", "M6"],
        help="Models to train. All M1-M6 are independently trained CNN models.",
    )

    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)

    # M4/M6 expected-lag regression settings.
    ap.add_argument("--expected_loss_weight", type=float, default=0.50)
    ap.add_argument("--expected_huber_beta", type=float, default=0.50)
    ap.add_argument("--soft_sigma_samples", type=float, default=None,
                    help="Override Gaussian label width in samples; default uses stored dataset labels.")

    ap.add_argument("--early_stop_metric", choices=["expected", "argmax"], default="expected")
    ap.add_argument("--train_batch_mode", choices=["interleaved", "sequential"], default="interleaved")
    ap.add_argument("--bn_recalibration_batches", type=int, default=128)
    ap.add_argument("--early_stop_min_delta", type=float, default=0.001)
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    if args.fixed_flight_ablation and args.hyperparam_sensitivity:
        ap.error("Choose only one of --fixed_flight_ablation and --hyperparam_sensitivity")
    if args.soft_sigma_samples is not None and args.soft_sigma_samples <= 0:
        ap.error("--soft_sigma_samples must be positive")
    if args.expected_loss_weight < 0:
        ap.error("--expected_loss_weight must be nonnegative")

    if args.hyperparam_sensitivity:
        run_hyperparam_sensitivity(args)
    elif args.fixed_flight_ablation:
        run_fixed_flight_ablation(args)
    else:
        args.out_dir = args.out_dir or "real_rtk_ablation_M1_M6"
        run_training(args)


def run_fixed_flight_ablation(args: argparse.Namespace) -> None:
    """Run the original, unweighted M6 trainer for three training-source groups."""
    from prepare_fixed_flight_ablation import prepare, prepare_equal_mixed

    source = Path(args.data_dir).resolve()
    data_root = (Path(args.ablation_data_root) if args.ablation_data_root else
                 Path(__file__).resolve().parent / "fixed_flight_ablation_main").resolve()
    output_root = (Path(args.out_dir) if args.out_dir else
                   Path(__file__).resolve().parent / "fixed_flight_ablation_m6").resolve()
    if output_root == data_root or output_root == source:
        raise ValueError("The model output directory must differ from all dataset directories")
    data_root.mkdir(parents=True, exist_ok=True)

    datasets = {
        "D1": (data_root / "D1_fixed_dataset", "fixed"),
        "D2": (data_root / "D2_flight_dataset", "flight"),
        "D4": (data_root / "D4_equal_mixed_dataset", "mixed_equal"),
    }
    for group in ("D1", "D2"):
        dataset, kind = datasets[group]
        if not dataset.exists():
            prepare(source, dataset, kind)

    d2_meta = load_dataset_meta(datasets["D2"][0])
    d2_samples = int(d2_meta["sample_counts"]["train"])
    d4_dataset = datasets["D4"][0]
    if not d4_dataset.exists():
        prepare_equal_mixed(source, d4_dataset, target_samples=d2_samples, seed=args.seed)

    # Check provenance and group sizes before starting any long-running training.
    for group, (dataset, kind) in datasets.items():
        meta = load_dataset_meta(dataset)
        ablation = meta.get("ablation", {})
        if ablation.get("train_source") != kind:
            raise ValueError(f"{group} is not a {kind} dataset: {dataset}")
        if Path(ablation.get("source_dataset", "")).resolve() != source:
            raise ValueError(f"{group} was prepared from another source dataset: {dataset}")
        if group == "D4" and int(meta["sample_counts"]["train"]) != d2_samples:
            raise ValueError("D4 and D2 training sample counts must match")
        if group == "D4" and int(ablation.get("seed", -1)) != args.seed:
            raise ValueError("Existing D4 was sampled with a different seed")
    print(f"[D1/D2/D4] Source dataset: {source}")
    print(f"[D1/D2/D4] D2 = D4 = {d2_samples} training pair samples")
    print(f"[D1/D2/D4] Model output root: {output_root}")

    for group, (dataset, _) in datasets.items():
        group_args = argparse.Namespace(**vars(args))
        group_args.data_dir = str(dataset)
        group_args.out_dir = str(output_root / group)
        group_args.models = ["M6"]
        print(f"\n[D1/D2/D4] Training {group} with original M6 settings", flush=True)
        run_training(group_args)


def run_training(args: argparse.Namespace,
                 configs: Optional[Dict[str, AblationConfig]] = None) -> None:

    configs = ABLATIONS if configs is None else configs

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_dataset_meta(data_dir)
    train_shards = list_shards(data_dir, "train")
    val_shards = list_shards(data_dir, "val")
    test_shards = list_shards(data_dir, "test")

    if not train_shards:
        raise ValueError("No train_*.npz shards were found.")
    if not val_shards:
        raise ValueError("No val_*.npz shards were found.")
    if not test_shards:
        raise ValueError("No test_*.npz shards were found.")

    num_train, n_alpha, n_lags = inspect_shards(train_shards)
    num_val, va, vl = inspect_shards(val_shards)
    num_test, ta, tl = inspect_shards(test_shards)
    if (va, vl) != (n_alpha, n_lags) or (ta, tl) != (n_alpha, n_lags):
        raise ValueError("train/val/test X_gcc shapes are inconsistent.")

    lag_grid = np.asarray(meta["lag_grid"], dtype=np.float32)
    alpha_list = np.asarray(meta["alpha_list"], dtype=np.float32)
    if lag_grid.shape != (n_lags,):
        raise ValueError(f"lag_grid shape={lag_grid.shape}, expected {(n_lags,)}")
    if alpha_list.shape != (n_alpha,):
        raise ValueError(f"alpha_list shape={alpha_list.shape}, expected {(n_alpha,)}")
    if args.soft_sigma_samples is not None and not np.array_equal(
        lag_grid, np.arange(-(n_lags // 2), n_lags // 2 + 1, dtype=np.float32)
    ):
        raise ValueError("Sigma override requires the centered integer lag grid used by this dataset")

    # Verify Standard-PHAT ablations can select alpha=1.
    standard_idx = find_standard_phat_index(alpha_list, target=1.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print("Real RTK CNN-TDOA ablation training")
    print(f"data_dir       : {data_dir}")
    print(f"out_dir        : {out_dir}")
    print(f"train/val/test : {num_train} / {num_val} / {num_test}")
    print(f"feature shape  : [{n_alpha}, {n_lags}]")
    print(f"alpha_list     : {alpha_list.tolist()}")
    print(f"standard PHAT  : index={standard_idx}, alpha={float(alpha_list[standard_idx])}")
    print(f"device         : {device}")
    if device.type == "cuda":
        print(f"gpu            : {torch.cuda.get_device_name(0)}")
    print(f"models         : {args.models}")
    print("=" * 88)

    # Shared CPU cache, preserving the original interleaved/BN strategy.
    train_cache = None
    if args.train_batch_mode == "interleaved" or args.bn_recalibration_batches != 0:
        print("[CACHE] Loading training shards once for all ablation models ...")
        train_cache = load_shard_cache(train_shards)

    # Save global ablation specification.
    save_json(
        out_dir / "ablation_definition.json",
        {
            "models": {name: asdict(cfg) for name, cfg in configs.items()},
            "important_note": (
                "Each selected model is trained independently with the same training loop. "
                "No class-balance, reliability, or RMS pair-weighting module is used."
            ),
            "dataset_meta": meta,
            "args": vars(args),
        },
    )

    reports: Dict[str, Dict] = {}

    # Train M1-M6 in fixed order when requested.
    for name in configs:
        if name not in args.models:
            continue
        reports[name] = train_one_model(
            configs[name],
            args,
            meta,
            train_shards,
            val_shards,
            test_shards,
            alpha_list,
            lag_grid,
            train_cache,
            device,
        )

    # If some models were not trained in this invocation, try to read existing reports.
    for name in configs:
        if name in reports:
            continue
        report_path = out_dir / name / "tdoa_cnn_report.json"
        if report_path.exists():
            with open(report_path, "r", encoding="utf-8") as f:
                reports[name] = json.load(f)

    summary_path = write_summary_csv(out_dir, reports, configs)
    print("\n" + "=" * 88)
    print("Ablation training completed.")
    print(f"Summary: {summary_path}")
    print("=" * 88)


def _resolve_recording(wav: str, source_data_dir: Path) -> Path:
    p = Path(wav)
    candidates = [p, Path(__file__).resolve().parent / p,
                  source_data_dir.parent / p, source_data_dir / p]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot find source WAV {wav}; tried: {candidates}")


def prepare_phat_step_dataset(source: Path, target: Path, step: float) -> Path:
    """Recompute only absent alpha channels from the same raw windows and pairs.

    Original shard rows, RTK labels, split membership and common alpha channels
    are preserved exactly. This avoids the invalid shortcut of interpolating GCC
    features in alpha space.
    """
    from build_real_rtk_absolute_cnn_tdoa_dataset import (
        gcc_multi_alpha_feature, preprocess_audio,
    )

    source = source.resolve()
    target = target.resolve()
    if source == target or source in target.parents:
        raise ValueError("PHAT variant directory must be outside the source dataset")
    source_meta = load_dataset_meta(source)
    old_alpha = np.asarray(source_meta["alpha_list"], dtype=np.float64)
    if not np.allclose(old_alpha, np.linspace(0, 1, 11), atol=1e-6):
        raise ValueError("PHAT sensitivity expects the original 0:0.1:1.0 dataset")
    n_intervals = round(1.0 / step)
    if abs(n_intervals * step - 1.0) > 1e-10:
        raise ValueError("PHAT step must divide the interval [0,1] exactly")
    new_alpha = np.linspace(0, 1, n_intervals + 1, dtype=np.float64)

    existing_meta_path = target / "dataset_meta.json"
    if existing_meta_path.exists():
        old = load_dataset_meta(target)
        provenance = old.get("hyperparam_sensitivity_source", {})
        if (Path(provenance.get("dataset", "")).resolve() != source or
                not np.allclose(old["alpha_list"], new_alpha, atol=1e-9) or
                old.get("sample_counts") != source_meta.get("sample_counts")):
            raise ValueError(f"Existing PHAT variant has incompatible provenance: {target}")
        expected = [p.name for split in ("train", "val", "test")
                    for p in list_shards(source, split)]
        if all((target / name).is_file() for name in expected):
            print(f"[PHAT DATASET] Reusing {target}", flush=True)
            return target

    target.mkdir(parents=True, exist_ok=True)
    pairs = np.load(source / "pairs.npy", allow_pickle=False)
    files = {int(item["file_index"]): item for item in source_meta["files"]}
    common = []
    missing = []
    for k, alpha in enumerate(new_alpha):
        matches = np.flatnonzero(np.isclose(old_alpha, alpha, atol=1e-9))
        (common if len(matches) else missing).append((k, int(matches[0]) if len(matches) else float(alpha)))
    missing_alpha = np.asarray([alpha for _, alpha in missing], dtype=np.float64)
    seg_len = int(source_meta["seg_len_samples"])
    max_lag = int(source_meta["max_lag"])
    cached_file_index = None
    cached_audio = None
    checked_files = set()

    for split in ("train", "val", "test"):
        for shard in list_shards(source, split):
            print(f"[PHAT DATASET] step={step:g} {shard.name}", flush=True)
            # Original shards include object-typed timestamp strings; this is
            # the user's trusted local dataset, not an external archive.
            with np.load(shard, allow_pickle=True) as loaded:
                arrays = {key: loaded[key] for key in loaded.files}
            for key in ("X_gcc", "pair_index", "file_index", "win_start_sample"):
                if key not in arrays:
                    raise KeyError(f"{shard} lacks {key}; cannot preserve sample alignment")
            original = arrays["X_gcc"]
            features = np.empty((len(original), len(new_alpha), original.shape[-1]), dtype=np.float16)
            for k, old_k in common:
                features[:, k, :] = original[:, old_k, :]
            for row in range(len(original)):
                file_index = int(arrays["file_index"][row])
                if file_index != cached_file_index:
                    info = files[file_index]
                    wav = _resolve_recording(info["wav"], source)
                    cached_audio, _, _, _ = preprocess_audio(
                        wav, info["crop_start_sec"], info["crop_end_sec"],
                        int(source_meta["fs_proc"]), float(source_meta["band_low_hz"]),
                        float(source_meta["band_high_hz"]),
                    )
                    cached_file_index = file_index
                start = int(arrays["win_start_sample"][row])
                stop = start + seg_len
                if start < 0 or stop > len(cached_audio):
                    raise ValueError(f"{shard} row {row}: window outside source WAV")
                pair_index = int(arrays["pair_index"][row])
                mic_i, mic_j = map(int, pairs[pair_index, :2])
                xi = cached_audio[start:stop, mic_i]
                xj = cached_audio[start:stop, mic_j]
                if file_index not in checked_files:
                    check = gcc_multi_alpha_feature(xi, xj, np.asarray([1.0]), max_lag)
                    old_k = int(np.flatnonzero(np.isclose(old_alpha, 1.0))[0])
                    mismatch = float(np.max(np.abs(check[0] - original[row, old_k].astype(np.float32))))
                    if mismatch > 0.05:
                        raise ValueError(
                            f"Raw WAV does not reproduce dataset feature for {info['wav']} "
                            f"(max difference {mismatch:.4g}); check source WAV/crop settings"
                        )
                    checked_files.add(file_index)
                computed = gcc_multi_alpha_feature(xi, xj, missing_alpha, max_lag)
                for missing_k, (channel_k, _) in enumerate(missing):
                    features[row, channel_k, :] = computed[missing_k]
                if (row + 1) % 10000 == 0:
                    print(f"    {row + 1}/{len(original)} samples", flush=True)
            arrays["X_gcc"] = features
            # Reliability is feature-derived but unused by this M6 trainer.
            arrays.pop("y_reliability", None)
            temp_path = target / (shard.name + ".tmp")
            with temp_path.open("wb") as output:
                np.savez_compressed(output, **arrays)
            temp_path.replace(target / shard.name)

    for name in ("pairs.npy", "pair_geom.npy"):
        shutil.copy2(source / name, target / name)
    variant_meta = dict(source_meta)
    variant_meta["out_dir"] = str(target)
    variant_meta["alpha_list"] = new_alpha.tolist()
    variant_meta["npz_keys"] = [k for k in source_meta.get("npz_keys", [])
                                if k != "y_reliability"]
    variant_meta["hyperparam_sensitivity_source"] = {
        "dataset": str(source), "phat_step": float(step),
        "feature_method": "raw WAV recomputation for absent alpha channels",
        "row_and_split_policy": "preserve original shard rows and RTK labels",
    }
    save_json(existing_meta_path, variant_meta)
    return target


def run_hyperparam_sensitivity(args: argparse.Namespace) -> None:
    """Six new one-factor M6 trainings; original M6 is the shared baseline."""
    source = Path(args.data_dir).resolve()
    source_meta = load_dataset_meta(source)
    if not np.allclose(source_meta["alpha_list"], np.linspace(0, 1, 11), atol=1e-6):
        raise ValueError("Source dataset must use the original PHAT step 0.1")
    if not math.isclose(float(source_meta["soft_sigma_samples"]), 1.5, abs_tol=1e-8):
        raise ValueError("Source dataset must use baseline Gaussian sigma 1.5")
    if not math.isclose(args.expected_loss_weight, 0.5, abs_tol=1e-8):
        raise ValueError("Sensitivity mode requires baseline --expected_loss_weight 0.5")
    if args.soft_sigma_samples is not None:
        raise ValueError("Sensitivity mode sets sigma per group; omit --soft_sigma_samples")
    output_root = (Path(args.out_dir) if args.out_dir else
                   Path(__file__).resolve().parent / "hyperparam_sensitivity_m6").resolve()
    if output_root == source or output_root in source.parents or source in output_root.parents:
        raise ValueError("Output root must be separate from the source dataset")
    output_root.mkdir(parents=True, exist_ok=True)

    groups = [
        ("H_PHAT025", "phat_step", 0.25, 0.25, 1.5, 0.5),
        ("H_PHAT005", "phat_step", 0.05, 0.05, 1.5, 0.5),
        ("H_SIGMA05", "sigma", 0.5, 0.1, 0.5, 0.5),
        ("H_SIGMA25", "sigma", 2.5, 0.1, 2.5, 0.5),
        ("H_LAMBDA01", "lambda", 0.1, 0.1, 1.5, 0.1),
        ("H_LAMBDA10", "lambda", 1.0, 0.1, 1.5, 1.0),
    ]
    all_names = {group[0] for group in groups}
    selected = (all_names if args.sensitivity_groups.strip().lower() == "all"
                else {s.strip().upper() for s in args.sensitivity_groups.split(",") if s.strip()})
    if not selected or not selected <= all_names:
        raise ValueError(f"--sensitivity_groups must contain only {sorted(all_names)}")
    for name, factor, value, phat_step, sigma, lam in groups:
        if name not in selected:
            continue
        data_dir = source
        if factor == "phat_step":
            data_dir = prepare_phat_step_dataset(
                source, output_root / "_datasets" / name, phat_step
            )
        group_args = argparse.Namespace(**vars(args))
        group_args.data_dir = str(data_dir)
        group_args.out_dir = str(output_root)
        group_args.models = [name]
        group_args.expected_loss_weight = lam
        group_args.soft_sigma_samples = sigma if factor == "sigma" else None
        cfg = replace(ABLATIONS["M6"], name=name,
                      description=f"M6 one-factor sensitivity: {factor}={value:g}")
        run_training(group_args, {name: cfg})
    summary = []
    completed_reports: Dict[str, Dict] = {}
    completed_configs: Dict[str, AblationConfig] = {}
    for name, factor, value, phat_step, sigma, lam in groups:
        report_path = output_root / name / "tdoa_cnn_report.json"
        if not report_path.is_file():
            continue
        with report_path.open("r", encoding="utf-8") as report_file:
            report = json.load(report_file)
        if report.get("status") != "complete":
            continue
        trained_args = report.get("args", {})
        expected_dataset = (output_root / "_datasets" / name if factor == "phat_step"
                            else source)
        if (Path(report.get("data_dir", "")).resolve() != expected_dataset.resolve() or
                not math.isclose(float(trained_args.get("expected_loss_weight", -1)), lam, abs_tol=1e-8) or
                (factor == "sigma" and not math.isclose(
                    float(trained_args.get("soft_sigma_samples") or -1), sigma, abs_tol=1e-8))):
            raise ValueError(f"Existing report does not match sensitivity setting {name}: {report_path}")
        test = report["test"]
        completed_reports[name] = report
        completed_configs[name] = replace(
            ABLATIONS["M6"], name=name,
            description=f"M6 one-factor sensitivity: {factor}={value:g}",
        )
        summary.append({
            "group": name, "changed_factor": factor, "changed_value": value,
            "phat_step": phat_step, "n_alpha": int(round(1 / phat_step)) + 1,
            "sigma_samples": sigma, "lambda_regression": lam, "epsilon": 1e-12,
            "best_epoch": report["best_epoch"],
            "test_mae_expected_samples": test["mae_expected_samples"],
            "test_rmse_expected_samples": test["rmse_expected_samples"],
            "test_p95_expected_samples": test["p95_expected_samples"],
            "model_dir": str(output_root / name),
        })
    if summary:
        with (output_root / "hyperparam_sensitivity_summary.csv").open(
            "w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        write_summary_csv(output_root, completed_reports, completed_configs)
    save_json(output_root / "ablation_definition.json", {
        "models": {name: asdict(cfg) for name, cfg in completed_configs.items()},
        "dataset_meta": source_meta,
        "sensitivity_groups": [row["group"] for row in summary],
    })
    save_json(output_root / "hyperparam_sensitivity_definition.json", {
        "source_dataset": str(source), "baseline": {
            "model": "original M6", "phat_step": 0.1,
            "sigma_samples": 1.5, "lambda_regression": 0.5,
            "epsilon": 1e-12,
        }, "planned_training_groups": sorted(all_names),
        "completed_training_groups": [row["group"] for row in summary],
        "lambda_zero_reference": "Original M5 has lambda=0 with the same Multi-PHAT/soft-label components",
        "comparison_rule": "Same source windows and RTK labels; use the same full-array DOA test set for paper metrics",
    })


if __name__ == "__main__":
    main()


# =========================================================
# Windows PowerShell example
# =========================================================
# python train_real_rtk_m1_m6.py \
#   --data_dir real_rtk_absolute_dataset_6_8_2 \
#   --out_dir real_rtk_ablation_M1_M6 \
#   --epochs 60 \
#   --batch_size 256 \
#   --lr 0.0003 \
#   --patience 5 \
#   --expected_loss_weight 0.50 \
#   --early_stop_metric expected \
#   --train_batch_mode interleaved \
#   --bn_recalibration_batches 128 \
#   --early_stop_min_delta 0.001
#
# D1/D2/D4 fixed-versus-flight ablation (PowerShell, from fpga_acoustic):
# D4 is built automatically on first run with the D2 training sample count;
# all three groups use the original M6 loss, network, and hyperparameters.
# python record_wav/train_real_rtk_m1_m6.py `
#   --data_dir record_wav/real_rtk_absolute_dataset_6_8_2 `
#   --fixed_flight_ablation `
#   --out_dir record_wav/fixed_flight_ablation_m6
#
# Six one-factor M6 sensitivity runs (PowerShell, from fpga_acoustic):
# python record_wav/train_real_rtk_m1_m6.py `
#   --data_dir record_wav/real_rtk_absolute_dataset_6_8_2 `
#   --hyperparam_sensitivity `
#   --out_dir record_wav/hyperparam_sensitivity_m6
# To resume a subset, add e.g. --sensitivity_groups H_SIGMA05,H_LAMBDA01.
# PHAT step variants reconstruct absent feature channels from the source WAVs;
# the first invocation may therefore take much longer than a lambda-only run.
