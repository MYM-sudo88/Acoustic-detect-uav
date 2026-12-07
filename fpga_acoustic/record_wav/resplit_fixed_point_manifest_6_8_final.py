
##分割真实RTK VS 声源检测角度数据集脚本
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create a 6_8 fixed-point manifest with selected files reassigned."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


VAL_NAMES = {
    "az_0_d8_h3_array_north_west_315",
    "az_0_d12_h2_array_north_west_315",
    "az_0_d4_h3_array_north_west_315",
}

TEST_NAMES = {
    "az_-90_d4_h3_array_north_west_315",
    "az_-90_d8_h3_array_north_west_315",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reassign selected fixed-point records to val/test in a manifest."
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=Path("record_wav/fixed_point_rtk_manifest_cleaned_6_8.json"),
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("record_wav/fixed_point_rtk_manifest_cleaned_6_8_resplit.json"),
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    items = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError(f"{args.input} must contain a JSON list")

    expected = VAL_NAMES | TEST_NAMES
    seen = set()
    changes = []
    for item in items:
        name = str(item.get("name", ""))
        if name in VAL_NAMES:
            old = item.get("split", "")
            item["split"] = "val"
            seen.add(name)
            changes.append((name, old, "val"))
        elif name in TEST_NAMES:
            old = item.get("split", "")
            item["split"] = "test"
            seen.add(name)
            changes.append((name, old, "test"))

    missing = sorted(expected - seen)
    if missing:
        raise ValueError("Missing manifest items: " + ", ".join(missing))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    counts = Counter(str(item.get("split", "")) for item in items)
    print(f"wrote: {args.output}")
    print("changes:")
    for name, old, new in changes:
        print(f"  {name}: {old} -> {new}")
    print("split counts:")
    for split in ("train", "val", "test"):
        print(f"  {split}: {counts.get(split, 0)}")


if __name__ == "__main__":
    main()
