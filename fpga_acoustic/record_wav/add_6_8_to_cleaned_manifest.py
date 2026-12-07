import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TARGET_MANIFEST = ROOT / "fixed_point_rtk_manifest_cleaned_6_8.json"
SOURCE_MANIFEST = ROOT / "fixed_point_rtk_manifest_cleaned.json"
RECORDS_DIR = ROOT / "real_uav_records"
RTK_DIR = ROOT / "rtk_csv"


def split_sort_key(path):
    match = re.search(r"_6_8_(train|val|test)_(\d+)_manifest_item\.json$", path.name)
    if not match:
        return (99, path.name)
    split_order = {"train": 0, "val": 1, "test": 2}
    return (split_order[match.group(1)], int(match.group(2)))


def main():
    manifest_path = TARGET_MANIFEST if TARGET_MANIFEST.exists() else SOURCE_MANIFEST
    with open(manifest_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list):
        raise ValueError(f"{manifest_path} must be a JSON list")

    existing_names = {str(item.get("name", "")).strip() for item in items}
    existing_wavs = {str(item.get("wav", "")) for item in items}

    added = []
    skipped = []
    manifest_items = sorted(
        RECORDS_DIR.glob("*_6_8_*_manifest_item.json"),
        key=split_sort_key,
    )

    for item_path in manifest_items:
        match = re.search(r"_6_8_(train|val|test)_(\d+)_manifest_item\.json$", item_path.name)
        if not match:
            continue

        split = match.group(1)
        rtk_stem = f"{split}_{match.group(2)}"
        rtk_csv = RTK_DIR / f"{rtk_stem}.csv"
        if not rtk_csv.exists():
            raise FileNotFoundError(f"Missing RTK CSV for {rtk_stem}: {rtk_csv}")

        with open(item_path, "r", encoding="utf-8") as f:
            entry = json.load(f)

        entry["name"] = str(entry.get("name") or f"6_8_{rtk_stem}").strip()
        entry["split"] = split
        entry["rtk_csv"] = f"rtk_csv\\{rtk_stem}.csv"
        entry["rtk_format"] = entry.get("rtk_format") or "nmea"
        entry["array_center_rtk_csv"] = "rtk_csv\\base_6_8.csv"
        entry["array_center_rtk_format"] = "nmea"
        entry["note"] = entry.get("note") or ""

        if entry["name"] in existing_names or entry.get("wav", "") in existing_wavs:
            skipped.append(entry["name"])
            continue

        items.append(entry)
        existing_names.add(entry["name"])
        existing_wavs.add(entry.get("wav", ""))
        added.append(entry["name"])

    with open(TARGET_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"output: {TARGET_MANIFEST}")
    print(f"total: {len(items)}")
    print(f"added: {len(added)}")
    for name in added:
        print(f"  + {name}")
    if skipped:
        print(f"skipped existing: {len(skipped)}")
        for name in skipped:
            print(f"  = {name}")


if __name__ == "__main__":
    main()
