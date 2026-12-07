# train_real_rtk_tdoa_cnn.py
# =========================================================
# Train a pair-wise CNN-TDOA model from the sharded dataset produced by
# build_real_rtk_absolute_cnn_tdoa_dataset.py.
#
# Input:
#   dataset_meta.json
#   train_*.npz / val_*.npz / test_*.npz
#
# Output:
#   tdoa_cnn.pt
#   tdoa_cnn_norm.npz
#   tdoa_cnn_report.json
# =========================================================

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TDOACNN(nn.Module):
    """Same architecture as the existing realtime CNN-TDOA runtime."""

    def __init__(self, n_alpha: int, n_lags: int, base_channels: int = 32, dropout: float = 0.2):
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

    def forward(self, x):
        # x: [B, 1, n_alpha, n_lags]
        z = self.encoder(x)
        z = self.pool(z)
        return self.head(z)


def list_shards(data_dir: Path, split: str) -> List[Path]:
    return sorted(data_dir.glob(f"{split}_*.npz"))


def load_dataset_meta(data_dir: Path) -> Dict:
    path = data_dir / "dataset_meta.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Wait until dataset construction has completed before training."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def inspect_shards(shards: List[Path]) -> Tuple[int, int, int]:
    if not shards:
        raise ValueError("No training shards were found.")
    total = 0
    shape = None
    for path in shards:
        with np.load(path, allow_pickle=False) as d:
            x_shape = tuple(d["X_gcc"].shape)
            if len(x_shape) != 3:
                raise ValueError(f"{path}: X_gcc must have shape [N, n_alpha, n_lags], got {x_shape}")
            if shape is None:
                shape = x_shape[1:]
            elif shape != x_shape[1:]:
                raise ValueError(f"{path}: inconsistent X_gcc shape {x_shape[1:]}, expected {shape}")
            total += int(x_shape[0])
    return total, int(shape[0]), int(shape[1])


def fit_normalization(train_shards: List[Path]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = 0
    sum_x = None
    sum_x2 = None
    histogram = None
    for path in train_shards:
        with np.load(path, allow_pickle=False) as d:
            x = d["X_gcc"].astype(np.float64)
            y = d["y_class"].astype(np.int64)
        if sum_x is None:
            sum_x = np.zeros(x.shape[1:], dtype=np.float64)
            sum_x2 = np.zeros(x.shape[1:], dtype=np.float64)
            histogram = np.zeros(x.shape[2], dtype=np.int64)
        sum_x += np.sum(x, axis=0)
        sum_x2 += np.sum(x * x, axis=0)
        histogram += np.bincount(y, minlength=x.shape[2])
        total += int(x.shape[0])
        print(f"[NORM] {path.name} | accumulated={total}", flush=True)
    if total <= 0:
        raise ValueError("Training shards contain no samples.")
    mu = sum_x / total
    var = np.maximum(sum_x2 / total - mu * mu, 0.0)
    sd = np.sqrt(var)
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32), histogram


def make_class_weights(histogram: np.ndarray, power: float, max_weight: float) -> np.ndarray:
    weights = np.ones_like(histogram, dtype=np.float32)
    observed = histogram > 0
    if power > 0 and np.any(observed):
        reference = float(np.mean(histogram[observed]))
        weights[observed] = (reference / histogram[observed].astype(np.float64)) ** float(power)
        weights[observed] = np.minimum(weights[observed], float(max_weight))
        weights[observed] /= float(np.mean(weights[observed]))
    return weights.astype(np.float32)


def load_shard_arrays(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {
            "X_gcc": d["X_gcc"],
            "y_class": d["y_class"],
            "y_soft": d["y_soft"],
            "y_lag_float": d["y_lag_float"],
            "y_reliability": d["y_reliability"],
        }


def load_shard_cache(shards: List[Path]) -> Dict[Path, Dict[str, np.ndarray]]:
    cache = {}
    total = 0
    for path in shards:
        cache[path] = load_shard_arrays(path)
        total += int(len(cache[path]["y_class"]))
        print(f"[CACHE] {path.name} | accumulated={total}", flush=True)
    return cache


def make_batch(
    arrays: Dict[str, np.ndarray],
    idx: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xb = ((arrays["X_gcc"][idx].astype(np.float32) - mu) / sd).astype(np.float32)
    return (
        torch.from_numpy(xb[:, None, :, :]),
        torch.from_numpy(arrays["y_class"][idx].astype(np.int64)),
        torch.from_numpy(arrays["y_soft"][idx].astype(np.float32)),
        torch.from_numpy(arrays["y_lag_float"][idx].astype(np.float32)),
        torch.from_numpy(arrays["y_reliability"][idx].astype(np.float32)),
    )


def iter_batches(
    shards: List[Path],
    batch_size: int,
    mu: np.ndarray,
    sd: np.ndarray,
    shuffle: bool,
    seed: int,
    batch_mode: str = "sequential",
    shard_cache: Optional[Dict[Path, Dict[str, np.ndarray]]] = None,
) -> Iterable[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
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
                batch_refs.append((path, indices[start:start + batch_size]))
        rng.shuffle(batch_refs)
        for path, idx in batch_refs:
            yield make_batch(shard_cache[path], idx, mu, sd)
        return

    for path in ordered_shards:
        arrays = shard_cache[path] if shard_cache is not None else load_shard_arrays(path)
        indices = np.arange(len(arrays["y_class"]))
        if shuffle:
            rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            yield make_batch(arrays, idx, mu, sd)


@torch.no_grad()
def recalibrate_batchnorm(
    model: nn.Module,
    shards: List[Path],
    batch_size: int,
    mu: np.ndarray,
    sd: np.ndarray,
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
    for xb, _, _, _, _ in iter_batches(
        shards,
        batch_size,
        mu,
        sd,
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


def soft_ce_loss(
    logits: torch.Tensor,
    y_soft: torch.Tensor,
    y_class: torch.Tensor,
    y_lag_float: torch.Tensor,
    reliability: torch.Tensor,
    lag_grid: torch.Tensor,
    class_weights: Optional[torch.Tensor],
    reliability_power: float,
    reliability_floor: float,
    expected_loss_weight: float,
    expected_huber_beta: float,
) -> torch.Tensor:
    loss_per_sample = -(y_soft * torch.log_softmax(logits, dim=1)).sum(dim=1)
    if expected_loss_weight > 0:
        prob = torch.softmax(logits, dim=1)
        pred_expected = torch.sum(prob * lag_grid[None, :], dim=1)
        regression = F.smooth_l1_loss(
            pred_expected,
            y_lag_float,
            reduction="none",
            beta=float(expected_huber_beta),
        )
        loss_per_sample = loss_per_sample + float(expected_loss_weight) * regression
    weights = torch.ones_like(loss_per_sample)
    if class_weights is not None:
        weights = weights * class_weights[y_class]
    if reliability_power > 0:
        rel = reliability.clamp(0.0, 1.0).pow(float(reliability_power))
        weights = weights * (float(reliability_floor) + (1.0 - float(reliability_floor)) * rel)
    return (loss_per_sample * weights).sum() / weights.sum().clamp(min=1e-12)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    shards: List[Path],
    batch_size: int,
    mu: np.ndarray,
    sd: np.ndarray,
    lag_grid: np.ndarray,
    device: torch.device,
) -> Dict:
    if not shards:
        return {"num_samples": 0}
    model.eval()
    lag_grid_t = torch.tensor(lag_grid, dtype=torch.float32, device=device)
    total_loss = 0.0
    total = 0
    argmax_errors = []
    expected_errors = []
    for xb, _, y_soft, y_lag_float, _ in iter_batches(
        shards, batch_size, mu, sd, shuffle=False, seed=0
    ):
        xb = xb.to(device, non_blocking=True)
        y_soft = y_soft.to(device, non_blocking=True)
        y_lag_float = y_lag_float.to(device, non_blocking=True)
        logits = model(xb)
        logp = torch.log_softmax(logits, dim=1)
        prob = torch.softmax(logits, dim=1)
        loss = -(y_soft * logp).sum(dim=1)
        pred_argmax = lag_grid_t[torch.argmax(logits, dim=1)]
        pred_expected = torch.sum(prob * lag_grid_t[None, :], dim=1)
        argmax_errors.append(torch.abs(pred_argmax - y_lag_float).cpu().numpy())
        expected_errors.append(torch.abs(pred_expected - y_lag_float).cpu().numpy())
        total_loss += float(loss.sum().item())
        total += int(xb.size(0))
    argmax_err = np.concatenate(argmax_errors)
    expected_err = np.concatenate(expected_errors)
    return {
        "num_samples": int(total),
        "soft_ce": float(total_loss / max(total, 1)),
        "mae_argmax_samples": float(np.mean(argmax_err)),
        "median_argmax_samples": float(np.median(argmax_err)),
        "mae_expected_samples": float(np.mean(expected_err)),
        "acc_argmax_le_0_5": float(np.mean(argmax_err <= 0.5)),
        "acc_argmax_le_1": float(np.mean(argmax_err <= 1.0)),
        "acc_argmax_le_2": float(np.mean(argmax_err <= 2.0)),
    }


def save_json(path: Path, obj: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Train CNN-TDOA from absolute RTK sharded NPZ files")
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="real_rtk_tdoa_model")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--log_interval", type=int, default=50, help="Print training progress every N batches; <=0 disables batch logs")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--class_balance_power", type=float, default=0.5)
    ap.add_argument("--max_class_weight", type=float, default=5.0)
    ap.add_argument("--reliability_power", type=float, default=0.50)
    ap.add_argument("--reliability_floor", type=float, default=0.50)
    ap.add_argument("--expected_loss_weight", type=float, default=0.50)
    ap.add_argument("--expected_huber_beta", type=float, default=0.50)
    ap.add_argument("--early_stop_metric", choices=["expected", "argmax"], default="expected")
    ap.add_argument(
        "--train_batch_mode",
        choices=["interleaved", "sequential"],
        default="interleaved",
        help="Interleave batches across shards so BatchNorm is not dominated by the last recording block.",
    )
    ap.add_argument(
        "--bn_recalibration_batches",
        type=int,
        default=128,
        help="Re-estimate BatchNorm statistics before validation; 0 disables and negative values use all train batches.",
    )
    ap.add_argument(
        "--early_stop_min_delta",
        type=float,
        default=0.001,
        help="Required validation MAE improvement in samples before resetting early-stop patience.",
    )
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "tdoa_cnn.pt"
    norm_path = out_dir / "tdoa_cnn_norm.npz"
    report_path = out_dir / "tdoa_cnn_report.json"

    meta = load_dataset_meta(data_dir)
    train_shards = list_shards(data_dir, "train")
    val_shards = list_shards(data_dir, "val")
    test_shards = list_shards(data_dir, "test")
    if not val_shards:
        raise ValueError("No val_*.npz shards were found. Validation data is required for early stopping.")
    if not test_shards:
        raise ValueError("No test_*.npz shards were found. Test data is required for the final report.")

    num_train, n_alpha, n_lags = inspect_shards(train_shards)
    num_val, val_alpha, val_lags = inspect_shards(val_shards)
    num_test, test_alpha, test_lags = inspect_shards(test_shards)
    if (val_alpha, val_lags) != (n_alpha, n_lags) or (test_alpha, test_lags) != (n_alpha, n_lags):
        raise ValueError("train/val/test X_gcc shapes are inconsistent.")

    lag_grid = np.asarray(meta["lag_grid"], dtype=np.float32)
    alpha_list = np.asarray(meta["alpha_list"], dtype=np.float32)
    if lag_grid.shape != (n_lags,):
        raise ValueError(f"lag_grid shape={lag_grid.shape}, expected {(n_lags,)}")
    if alpha_list.shape != (n_alpha,):
        raise ValueError(f"alpha_list shape={alpha_list.shape}, expected {(n_alpha,)}")

    print("=" * 80)
    print("Train real RTK CNN-TDOA")
    print(f"data_dir       : {data_dir}")
    print(f"out_dir        : {out_dir}")
    print(f"train samples  : {num_train} | shards={len(train_shards)}")
    print(f"val samples    : {num_val} | shards={len(val_shards)}")
    print(f"test samples   : {num_test} | shards={len(test_shards)}")
    print(f"feature shape  : [{n_alpha}, {n_lags}]")
    print(f"batch mode     : {args.train_batch_mode}")
    print(f"BN recalibrate : {args.bn_recalibration_batches} batches")
    print("=" * 80)

    mu, sd, histogram = fit_normalization(train_shards)
    class_weights_np = make_class_weights(
        histogram, power=args.class_balance_power, max_weight=args.max_class_weight
    )
    np.savez_compressed(
        norm_path,
        mu=mu,
        sd=sd,
        n_alpha=np.int64(n_alpha),
        n_lags=np.int64(n_lags),
        alpha_list=alpha_list,
        lag_grid=lag_grid,
        class_histogram=histogram,
        class_weights=class_weights_np,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"device         : {device}")
    if device.type == "cuda":
        print(f"gpu            : {torch.cuda.get_device_name(0)}")
    print(f"amp            : {use_amp}")

    train_shard_cache = None
    if args.train_batch_mode == "interleaved" or args.bn_recalibration_batches != 0:
        print("[CACHE] loading training shards for interleaved batches", flush=True)
        train_shard_cache = load_shard_cache(train_shards)

    model = TDOACNN(
        n_alpha=n_alpha,
        n_lags=n_lags,
        base_channels=args.base_channels,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    lag_grid_t = torch.tensor(lag_grid, dtype=torch.float32, device=device)

    best_val_mae = float("inf")
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0
    history = []

    initial_bn_batches = 0
    if args.bn_recalibration_batches != 0:
        initial_bn_batches = recalibrate_batchnorm(
            model,
            train_shards,
            args.batch_size,
            mu,
            sd,
            device,
            seed=args.seed,
            shard_cache=train_shard_cache,
            max_batches=args.bn_recalibration_batches,
        )
    print("[VAL]   epoch=000 | untrained baseline", flush=True)
    initial_val = evaluate(model, val_shards, args.batch_size, mu, sd, lag_grid, device)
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
        f"Epoch 000 | untrained baseline | "
        f"val_soft_ce={initial_val['soft_ce']:.4f} | "
        f"val_mae_argmax={initial_val['mae_argmax_samples']:.3f} | "
        f"val_mae_expected={initial_val['mae_expected_samples']:.3f} | "
        f"val_acc<=1={initial_val['acc_argmax_le_1']:.3f} | "
        f"val_acc<=2={initial_val['acc_argmax_le_2']:.3f}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_lr = float(optimizer.param_groups[0]["lr"])
        train_loss_sum = 0.0
        train_count = 0
        batch_count = 0
        total_batches = int(math.ceil(num_train / max(args.batch_size, 1)))
        print(f"[TRAIN] epoch={epoch:03d}/{args.epochs:03d} | batches={total_batches}", flush=True)
        for xb, y_class, y_soft, y_lag_float, reliability in iter_batches(
            train_shards,
            args.batch_size,
            mu,
            sd,
            shuffle=True,
            seed=args.seed + epoch,
            batch_mode=args.train_batch_mode,
            shard_cache=train_shard_cache,
        ):
            xb = xb.to(device, non_blocking=True)
            y_class = y_class.to(device, non_blocking=True)
            y_soft = y_soft.to(device, non_blocking=True)
            y_lag_float = y_lag_float.to(device, non_blocking=True)
            reliability = reliability.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(xb)
                loss = soft_ce_loss(
                    logits,
                    y_soft,
                    y_class,
                    y_lag_float,
                    reliability,
                    lag_grid_t,
                    class_weights=class_weights,
                    reliability_power=args.reliability_power,
                    reliability_floor=args.reliability_floor,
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
            if args.log_interval > 0 and (
                batch_count % args.log_interval == 0 or batch_count == total_batches
            ):
                running_loss = float(train_loss_sum / max(train_count, 1))
                print(
                    f"        batch={batch_count:04d}/{total_batches:04d} | "
                    f"samples={train_count}/{num_train} | "
                    f"running_loss={running_loss:.4f}",
                    flush=True,
                )

        bn_batches = 0
        if args.bn_recalibration_batches != 0:
            print(f"[BN]    epoch={epoch:03d}/{args.epochs:03d} | recalibrating", flush=True)
            bn_batches = recalibrate_batchnorm(
                model,
                train_shards,
                args.batch_size,
                mu,
                sd,
                device,
                seed=args.seed + 100000 + epoch,
                shard_cache=train_shard_cache,
                max_batches=args.bn_recalibration_batches,
            )
        print(f"[VAL]   epoch={epoch:03d}/{args.epochs:03d}", flush=True)
        val = evaluate(model, val_shards, args.batch_size, mu, sd, lag_grid, device)
        train_loss = float(train_loss_sum / max(train_count, 1))
        row = {
            "epoch": int(epoch),
            "phase": "train",
            "lr": epoch_lr,
            "train_loss": train_loss,
            "bn_recalibration_batches": int(bn_batches),
            "val": val,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
            f"val_soft_ce={val['soft_ce']:.4f} | "
            f"val_mae_argmax={val['mae_argmax_samples']:.3f} | "
            f"val_mae_expected={val['mae_expected_samples']:.3f} | "
            f"val_acc<=1={val['acc_argmax_le_1']:.3f} | "
            f"val_acc<=2={val['acc_argmax_le_2']:.3f}",
            flush=True,
        )
        scheduler.step()

        val_metric_key = "mae_expected_samples" if args.early_stop_metric == "expected" else "mae_argmax_samples"
        val_mae = float(val[val_metric_key])
        if val_mae < best_val_mae - float(args.early_stop_min_delta):
            best_val_mae = val_mae
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state": best_state,
                    "n_alpha": int(n_alpha),
                    "n_lags": int(n_lags),
                    "base_channels": int(args.base_channels),
                    "dropout": float(args.dropout),
                    "alpha_list": alpha_list.tolist(),
                    "lag_grid": lag_grid.tolist(),
                    "max_lag": int(meta["max_lag"]),
                    "training_expected_loss_weight": float(args.expected_loss_weight),
                    "training_expected_huber_beta": float(args.expected_huber_beta),
                    "training_early_stop_metric": str(args.early_stop_metric),
                    "training_best_epoch": int(best_epoch),
                    "training_batch_mode": str(args.train_batch_mode),
                    "training_bn_recalibration_batches": int(args.bn_recalibration_batches),
                    "training_early_stop_min_delta": float(args.early_stop_min_delta),
                },
                model_path,
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        save_json(
            report_path,
            {
                "status": "training",
                "data_dir": str(data_dir),
                "out_dir": str(out_dir),
                "best_val_mae_samples": float(best_val_mae),
                "best_val_metric": str(args.early_stop_metric),
                "best_epoch": best_epoch,
                "history": history,
            },
        )
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    test = evaluate(model, test_shards, args.batch_size, mu, sd, lag_grid, device)
    report = {
        "status": "complete",
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "model": str(model_path),
        "norm": str(norm_path),
        "num_samples": {"train": num_train, "val": num_val, "test": num_test},
        "num_shards": {
            "train": len(train_shards),
            "val": len(val_shards),
            "test": len(test_shards),
        },
        "n_alpha": int(n_alpha),
        "n_lags": int(n_lags),
        "alpha_list": alpha_list.astype(float).tolist(),
        "lag_grid": lag_grid.astype(float).tolist(),
        "class_histogram": histogram.astype(int).tolist(),
        "class_weights": class_weights_np.astype(float).tolist(),
        "best_val_mae_samples": float(best_val_mae),
        "best_val_metric": str(args.early_stop_metric),
        "best_epoch": best_epoch,
        "test": test,
        "args": vars(args),
        "history": history,
    }
    save_json(report_path, report)
    print("=" * 80)
    print(f"model  : {model_path}")
    print(f"norm   : {norm_path}")
    print(f"report : {report_path}")
    print(f"test   : {test}")
    print("=" * 80)


if __name__ == "__main__":
    main()


# Example:
# python train_real_rtk_tdoa_cnn.py `
#   --data_dir real_rtk_absolute_dataset_6_8_2 `
#   --out_dir real_rtk_absolute_fixed_split_6_8_2 `
#   --epochs 60 `
#   --batch_size 256 `
#   --lr 0.0003 `
#   --patience 5 `
#   --expected_loss_weight 0.50 `
#   --early_stop_metric expected `
#   --train_batch_mode interleaved `
#   --bn_recalibration_batches 128 `
#   --early_stop_min_delta 0.001
