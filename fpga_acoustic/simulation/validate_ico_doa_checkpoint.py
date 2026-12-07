"""Diagnose icoDOA on strong_3 validation scenes before full test evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import icoCNN
from ico_doa_baseline import R, load_runtime
from train_ico_doa_baseline import read_split


HERE = Path(__file__).resolve().parent


def direction_to_angles(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    return np.rad2deg(np.arctan2(u[..., 1], u[..., 0])), np.rad2deg(
        np.arcsin(np.clip(u[..., 2], -1, 1)))


def angular_error(u: np.ndarray, truth: np.ndarray) -> np.ndarray:
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    return np.rad2deg(np.arccos(np.clip(np.sum(u * truth, axis=-1), -1, 1)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "results/best.pt")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "cache_angle_balanced_v4")
    parser.add_argument("--split", choices=("val", "fixed"), default="val")
    parser.add_argument("--output", type=Path, default=HERE / "results/val_diagnostics.csv")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    dataset = read_split(args.cache_dir, args.split)
    features, truth_tensor = dataset.tensors
    truth = truth_tensor.numpy().astype(np.float64)
    runtime = load_runtime(args.checkpoint)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(features), args.batch_size):
            batch = features[start:start + args.batch_size].to(runtime["device"])
            out = runtime["model"](batch)[:, -3:].mean(dim=1)
            predictions.append(out.cpu().numpy())
    pred = np.concatenate(predictions).astype(np.float64)
    grid = icoCNN.icosahedral_grid_coordinates(R).astype(np.float64)
    grid /= np.linalg.norm(grid, axis=-1, keepdims=True)
    score = features[:, 0].numpy().mean(axis=1)
    score = np.where(grid[..., 2][None] >= -1e-7, score, -np.inf)
    peak = grid.reshape(-1, 3)[score.reshape(len(features), -1).argmax(axis=1)]
    true_az, true_el = direction_to_angles(truth)
    pred_az, pred_el = direction_to_angles(pred)
    peak_az, peak_el = direction_to_angles(peak)
    output = pd.DataFrame({
        "az_true_deg": true_az, "el_true_deg": true_el,
        "az_pred_deg": pred_az, "el_pred_deg": pred_el,
        "az_map_peak_deg": peak_az, "el_map_peak_deg": peak_el,
        "model_ang_error_deg": angular_error(pred, truth),
        "map_peak_ang_error_deg": angular_error(peak, truth),
        "model_vector_norm": np.linalg.norm(pred, axis=1),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    for label, col in (("model", "model_ang_error_deg"),
                       ("raw SRP map peak", "map_peak_ang_error_deg")):
        print(f"{label}: mean={output[col].mean():.3f} deg, "
              f"P95={output[col].quantile(.95):.3f} deg")
    print(f"Saved {len(output)} strong_3 {args.split} validation scenes to {args.output}")


if __name__ == "__main__":
    main()
