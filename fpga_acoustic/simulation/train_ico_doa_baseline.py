"""Train icoDOA on angle-balanced, paper-aligned 48 kHz synthetic scenes.

Train sources: strong_1, strong_2, strong_4. Both random and fixed-angle
validation use strong_3. strong_5 is reserved for the three evaluations.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# Select the physical GPU before importing PyTorch or the simulation module.
# With CUDA_VISIBLE_DEVICES=1, the V100 at nvidia-smi index 1 is cuda:0 here.
_gpu_parser = argparse.ArgumentParser(add_help=False)
_gpu_parser.add_argument("--physical-gpu-id", type=int)
_gpu_args, _ = _gpu_parser.parse_known_args(sys.argv[1:])
if _gpu_args.physical_gpu_id is not None:
    if _gpu_args.physical_gpu_id < 0:
        _gpu_parser.error("--physical-gpu-id must be nonnegative")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_gpu_args.physical_gpu_id)
    os.environ["ACOUSTIC_SIM_GPU_ID"] = str(_gpu_args.physical_gpu_id)

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ico_doa_baseline import C, HOP, PROFILE_32CH, R, WIN, UpperHemisphereIcoTempCNN
from ico_doa_synthetic_5_11 import build_cache, load_manifest

HERE = Path(__file__).resolve().parent


def read_split(cache_dir: Path, split: str):
    shards = sorted(cache_dir.glob(f"{split}_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No {split} cache in {cache_dir}")
    features, directions = [], []
    for shard in shards:
        with np.load(shard) as item:
            if "feature_profile" not in item or str(item["feature_profile"]) != PROFILE_32CH:
                raise ValueError(f"Obsolete feature cache {shard}; rebuild with the v4 adapter")
            features.append(item["features"].astype(np.float32))
            directions.append(item["direction"].astype(np.float32))
    return TensorDataset(torch.from_numpy(np.concatenate(features)),
                         torch.from_numpy(np.concatenate(directions)))


def angular_error(pred: torch.Tensor, target: torch.Tensor):
    pred = torch.nn.functional.normalize(pred, dim=-1)
    cosine = (pred * target).sum(-1).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cosine)).mean()


def evaluate(model, loader, device):
    model.eval()
    mse_sum = error_sum = 0.0
    count = 0
    with torch.no_grad():
        for features, direction in loader:
            features, direction = features.to(device), direction.to(device)
            prediction = model(features)[:, -3:].mean(dim=1)
            prediction = torch.nn.functional.normalize(prediction, dim=-1)
            n = len(direction)
            mse_sum += float(torch.nn.functional.mse_loss(prediction, direction).item()) * n
            error_sum += float(angular_error(prediction, direction).item()) * n
            count += n
    return mse_sum / count, error_sum / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-every-batches", type=int, default=20,
                        help="Print training progress every N batches (also prints batch 1)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda",
                        help="Training device; defaults to CUDA and fails if CUDA is unavailable. Use 'cpu' explicitly if intended.")
    parser.add_argument("--physical-gpu-id", type=int, default=None,
                        help="Physical nvidia-smi GPU index; selected before PyTorch import. It becomes cuda:0 inside this process.")
    parser.add_argument("--cache-only", action="store_true", help="Use existing feature cache")
    parser.add_argument("--build-cache-only", action="store_true")
    parser.add_argument("--verify-scenes-only", action="store_true",
                        help="Check source split and angle-balanced scene counts without extracting maps")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-scenes-per-split", type=int, default=None,
                        help="Smoke test only; do not use for reported results")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.log_every_batches < 1:
        parser.error("epochs, batch-size, patience and log-every-batches must be positive")
    if args.physical_gpu_id is not None and args.device not in ("cuda", "cuda:0"):
        parser.error("With --physical-gpu-id, use the default --device cuda (logical cuda:0)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    manifest_path = HERE / "ico_doa_synthetic_5_11_manifest.json"
    manifest = load_manifest(manifest_path)
    cache_dir = args.cache_dir or HERE / ("cache_smoke_v4" if args.max_scenes_per_split else "cache_angle_balanced_v4")
    if args.verify_scenes_only:
        records = build_cache(manifest, HERE / "datasets_hhxx" / "extract_wav",
                              cache_dir, verify_only=True)
        counts = {split: sum(r["split"] == split for r in records)
                  for split in ("train", "val", "fixed")}
        print(f"Scene plan: {counts}; source split verified; no strong_5 scenes", flush=True)
        return
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must be 'cpu' or a CUDA device such as 'cuda' or 'cuda:0'")
    if not args.build_cache_only:
        print(f"PyTorch={torch.__version__} compiled_CUDA={torch.version.cuda} "
              f"CUDA_available={torch.cuda.is_available()} "
              f"CUDA_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} "
              f"physical_gpu_id={args.physical_gpu_id if args.physical_gpu_id is not None else '<auto>'}", flush=True)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment. Install a CUDA-enabled PyTorch "
                               "build and check the NVIDIA driver, or pass --device cpu explicitly.")
        device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print(f"Neural-network training will use {device} ({device_name}); "
              "feature-map cache generation uses CPU.", flush=True)
    if not args.cache_only:
        print("Building 48 kHz, 32-channel, 496-pair icoDOA map cache...", flush=True)
        records = build_cache(manifest, HERE / "datasets_hhxx" / "extract_wav", cache_dir,
                              max_scenes_per_split=args.max_scenes_per_split)
        (cache_dir / "scene_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if args.build_cache_only:
        return
    train = read_split(cache_dir, "train")
    val = read_split(cache_dir, "val")
    fixed = read_split(cache_dir, "fixed")
    print(f"train={len(train)} val={len(val)} fixed={len(fixed)} "
          f"feature_shape={tuple(train.tensors[0].shape[1:])}", flush=True)
    model = UpperHemisphereIcoTempCNN(R, C).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    fixed_loader = DataLoader(fixed, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Training device={device} ({device_name}); "
          f"train_batches={len(train_loader)} val_batches={len(val_loader)} "
          f"fixed_batches={len(fixed_loader)}", flush=True)
    out = args.out_dir or HERE / ("results_smoke_v4" if args.max_scenes_per_split else "results")
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        print(f"epoch {epoch:03d}/{args.epochs} training started", flush=True)
        model.train()
        train_loss = []
        for batch_index, (features, direction) in enumerate(train_loader, start=1):
            features, direction = features.to(device), direction.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features)[:, -3:].mean(dim=1)
            prediction = torch.nn.functional.normalize(prediction, dim=-1)
            loss = torch.nn.functional.mse_loss(prediction, direction)
            loss.backward()
            optimizer.step()
            train_loss.append(float(loss.item()))
            if (batch_index == 1 or batch_index % args.log_every_batches == 0 or
                    batch_index == len(train_loader)):
                elapsed = time.perf_counter() - epoch_start
                eta_seconds = elapsed / batch_index * (len(train_loader) - batch_index)
                print(f"epoch {epoch:03d}/{args.epochs} batch "
                      f"{batch_index:03d}/{len(train_loader)} "
                      f"train_mse={np.mean(train_loss):.5f} "
                      f"elapsed={elapsed:.0f}s eta={eta_seconds:.0f}s", flush=True)
        print(f"epoch {epoch:03d}/{args.epochs} validating "
              f"({len(val)} random + {len(fixed)} fixed scenes)...", flush=True)
        val_mse, val_error = evaluate(model, val_loader, device)
        fixed_mse, fixed_error = evaluate(model, fixed_loader, device)
        selection_error = max(val_error, fixed_error)
        row = {"epoch": epoch, "train_mse": float(np.mean(train_loss)),
               "val_mse": val_mse, "val_angular_mae_deg": val_error,
               "fixed_mse": fixed_mse, "fixed_angular_mae_deg": fixed_error,
               "selection_angular_mae_deg": selection_error}
        history.append(row)
        print(f"epoch {epoch:03d}/{args.epochs} train_mse={row['train_mse']:.5f} "
              f"random_val={val_error:.3f}deg fixed_val={fixed_error:.3f}deg "
              f"selection={selection_error:.3f}deg "
              f"epoch_time={time.perf_counter() - epoch_start:.0f}s", flush=True)
        if selection_error < best - 1e-5:
            best, stale = selection_error, 0
            torch.save({"model_state": model.state_dict(), "feature_profile": PROFILE_32CH,
                        "r": R, "channels": C, "win": WIN, "hop": HOP,
                        "epoch": epoch, "val_mse": row["val_mse"],
                        "val_angular_mae_deg": val_error,
                        "fixed_angular_mae_deg": fixed_error,
                        "selection_angular_mae_deg": best,
                        "manifest": manifest_path.name,
                        "scene_profile": "48k_paper_synthesis_angle_balanced_v4",
                        "train_scene_count": len(train), "val_scene_count": len(val),
                        "fixed_val_scene_count": len(fixed),
                        "loss_profile": "normalized_mean_last3_direction_mse"}, out / "best.pt")
        else:
            stale += 1
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if stale >= args.patience:
            print(f"Early stopping after {epoch} epochs; best validation angular MAE={best:.3f}deg", flush=True)
            break
    print(f"Saved checkpoint: {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
