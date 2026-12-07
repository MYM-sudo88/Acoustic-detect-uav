"""Make fixed-only and flight-only training datasets from an existing RTK dataset.

The validation and test shards are copied unchanged. Original file indices are
retained so the evaluation script can use the source dataset's file map.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np


def prepare(source: Path, destination: Path, kind: str) -> dict:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {destination}")
    with (source / "dataset_meta.json").open(encoding="utf-8") as handle:
        meta = json.load(handle)

    files = meta["files"]
    train_files = [entry for entry in files if entry["split"] == "train"]
    if not train_files or not all("name" in entry and "file_index" in entry for entry in train_files):
        raise ValueError("The source metadata has no usable training file map")
    fixed_ids = {int(entry["file_index"]) for entry in train_files if entry["name"].startswith("az_")}
    flight_ids = {int(entry["file_index"]) for entry in train_files if not entry["name"].startswith("az_")}
    if not fixed_ids or not flight_ids or fixed_ids & flight_ids:
        raise ValueError("Expected disjoint fixed-point and flight training files")
    selected_ids = fixed_ids if kind == "fixed" else flight_ids

    destination.mkdir(parents=True)
    for path in (source / "pairs.npy", source / "pair_geom.npy", *source.glob("val_*.npz"), *source.glob("test_*.npz")):
        shutil.copy2(path, destination / path.name)

    shard_count = 0
    sample_count = 0
    observed_ids = set()
    for path in sorted(source.glob("train_*.npz")):
        with np.load(path, allow_pickle=True) as data:
            indices = data["file_index"]
            mask = np.isin(indices, list(selected_ids))
            if not np.any(mask):
                continue
            observed_ids.update(map(int, np.unique(indices[mask])))
            arrays = {key: data[key][mask] for key in data.files}
        out_path = destination / f"train_{shard_count:03d}.npz"
        np.savez_compressed(out_path, **arrays)
        sample_count += int(np.count_nonzero(mask))
        shard_count += 1
        print(f"{kind}: {out_path.name}: {int(np.count_nonzero(mask))} samples", flush=True)

    if observed_ids != selected_ids or sample_count == 0:
        raise ValueError(f"Training file mismatch: expected={selected_ids}, observed={observed_ids}")
    meta["out_dir"] = str(destination)
    meta["sample_counts"]["train"] = sample_count
    meta["shard_counts"]["train"] = shard_count
    meta["ablation"] = {
        "source_dataset": str(source.resolve()),
        "train_source": kind,
        "selected_train_file_indices": sorted(selected_ids),
        "validation_and_test": "Copied unchanged from source dataset",
    }
    with (destination / "dataset_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
    return {"kind": kind, "train_samples": sample_count, "train_shards": shard_count,
            "train_files": len(selected_ids), "dataset": str(destination)}


def plan_equal_mixed_windows(source: Path, target_samples: int, seed: int = 1234) -> tuple[set[tuple[int, int]], dict]:
    """Select whole 64-pair windows, half fixed and half flight, from training only."""
    with (source / "dataset_meta.json").open(encoding="utf-8") as handle:
        meta = json.load(handle)
    train_files = [entry for entry in meta["files"] if entry["split"] == "train"]
    fixed_ids = {int(entry["file_index"]) for entry in train_files if entry["name"].startswith("az_")}
    flight_ids = {int(entry["file_index"]) for entry in train_files if not entry["name"].startswith("az_")}
    if not fixed_ids or not flight_ids or fixed_ids & flight_ids:
        raise ValueError("Expected disjoint fixed-point and flight training files")

    pair_counts: Counter[tuple[int, int]] = Counter()
    for path in sorted(source.glob("train_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            pair_counts.update(zip(data["file_index"].astype(int).tolist(),
                                   data["win_start_sample"].astype(int).tolist()))
    if not pair_counts or set(file_id for file_id, _ in pair_counts) != fixed_ids | flight_ids:
        raise ValueError("Source training windows do not match the metadata file map")
    if set(pair_counts.values()) != {64}:
        raise ValueError("D4 requires exactly 64 microphone-pair rows per complete window")
    if target_samples <= 0 or target_samples % 64:
        raise ValueError("target_samples must be a positive multiple of 64")

    target_windows = target_samples // 64
    targets = {"fixed": (target_windows + 1) // 2, "flight": target_windows // 2}
    rng = np.random.default_rng(seed)
    selected: set[tuple[int, int]] = set()
    chosen_by_file: dict[str, int] = {}
    for kind, file_ids in (("fixed", fixed_ids), ("flight", flight_ids)):
        by_file = {file_id: sorted(key for key in pair_counts if key[0] == file_id)
                   for file_id in sorted(file_ids)}
        available = sum(map(len, by_file.values()))
        target = targets[kind]
        if target > available:
            raise ValueError(f"Not enough {kind} windows: requested={target}, available={available}")
        exact = {file_id: target * len(keys) / available for file_id, keys in by_file.items()}
        quotas = {file_id: int(np.floor(value)) for file_id, value in exact.items()}
        remaining = target - sum(quotas.values())
        for file_id in sorted(by_file, key=lambda i: (-(exact[i] - quotas[i]), i))[:remaining]:
            quotas[file_id] += 1
        for file_id, keys in by_file.items():
            chosen = rng.choice(len(keys), size=quotas[file_id], replace=False)
            selected.update(keys[int(i)] for i in chosen)
            chosen_by_file[str(file_id)] = quotas[file_id]

    if len(selected) != target_windows:
        raise AssertionError("D4 window selection count mismatch")
    return selected, {
        "seed": int(seed),
        "target_train_samples": int(target_samples),
        "train_windows": int(target_windows),
        "fixed_windows": int(targets["fixed"]),
        "flight_windows": int(targets["flight"]),
        "train_windows_by_file_index": chosen_by_file,
    }


def prepare_equal_mixed(source: Path, destination: Path, target_samples: int, seed: int = 1234) -> dict:
    """Build D4 with the same number of pair samples as D2, preserving val/test."""
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {destination}")
    selected, selection = plan_equal_mixed_windows(source, target_samples, seed)
    temporary = destination.with_name(destination.name + ".building")
    if temporary.exists():
        raise FileExistsError(f"Incomplete temporary dataset exists: {temporary}")
    temporary.mkdir(parents=True)
    with (source / "dataset_meta.json").open(encoding="utf-8") as handle:
        meta = json.load(handle)
    for path in (source / "pairs.npy", source / "pair_geom.npy", *source.glob("val_*.npz"), *source.glob("test_*.npz")):
        shutil.copy2(path, temporary / path.name)

    shard_count = 0
    sample_count = 0
    for path in sorted(source.glob("train_*.npz")):
        with np.load(path, allow_pickle=True) as data:
            mask = np.fromiter(
                ((int(file_id), int(start)) in selected
                 for file_id, start in zip(data["file_index"], data["win_start_sample"])),
                dtype=bool, count=len(data["file_index"]),
            )
            if not mask.any():
                continue
            arrays = {key: data[key][mask] for key in data.files}
        output = temporary / f"train_{shard_count:03d}.npz"
        np.savez_compressed(output, **arrays)
        sample_count += int(mask.sum())
        shard_count += 1
        print(f"mixed_equal: {output.name}: {int(mask.sum())} samples", flush=True)
    if sample_count != target_samples:
        raise AssertionError(f"D4 sample mismatch: expected={target_samples}, actual={sample_count}")

    meta["out_dir"] = str(destination)
    meta["sample_counts"]["train"] = sample_count
    meta["shard_counts"]["train"] = shard_count
    meta["ablation"] = {
        "source_dataset": str(source.resolve()),
        "train_source": "mixed_equal",
        "selection_unit": "complete 64-pair time window",
        "validation_and_test": "Copied unchanged from source dataset",
        **selection,
    }
    with (temporary / "dataset_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
    temporary.rename(destination)
    return {"kind": "mixed_equal", "train_samples": sample_count,
            "train_shards": shard_count, "dataset": str(destination), **selection}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out_root", type=Path, required=True)
    args = parser.parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    summaries = [prepare(args.source, args.out_root / f"D{number}_{kind}_dataset", kind)
                 for number, kind in ((1, "fixed"), (2, "flight"))]
    with (args.out_root / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summaries, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
