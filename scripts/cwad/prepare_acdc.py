# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Convert the ACDC adverse-conditions dataset into the six-class YOLO layout used for unseen-domain testing.

ACDC (Sakaridis et al., ICCV 2021, https://acdc.vision.ee.ethz.ch) ships official detection annotations as COCO JSON
in the `gt_detection` package. This script maps those annotations onto the CWAD-YOLO class space: bicycle, bus, car,
truck, motorcycle and person. Riders are folded into ``person``; ``train`` has no counterpart in the six-class scheme
and is dropped along with any non-thing category.

Expected layout under `--raw`:
    rgb_anon/{condition}/{split}/{sequence}/{sequence}_frame_{frame:06d}_rgb_anon.png
    gt_detection/{condition}/instancesonly_{condition}_{split}_gt_detection.json

ACDC is used **only** for final cross-domain evaluation: this script never touches training data, and the default
split is the labelled ``val`` split (406 adverse images: fog 100, night 106, rain 100, snow 100).

Example:
    python scripts/cwad/prepare_acdc.py --raw datasets/raw/ACDC --out datasets/acdc6 --split val
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2

CLASSES = ("car", "bus", "truck", "motorcycle", "bicycle", "person")
# ACDC uses the eight Cityscapes thing categories; riders become persons and train has no six-class counterpart
ALIASES = {"car": "car", "bus": "bus", "truck": "truck", "motorcycle": "motorcycle", "bicycle": "bicycle",
           "person": "person", "rider": "person"}
CONDITIONS = ("fog", "night", "rain", "snow")


def load_annotations(root: Path, split: str) -> tuple[dict[str, list[tuple[str, list[float]]]], dict[str, tuple[int, int]]]:
    """Read every ACDC COCO detection file for one split.

    Args:
        root (Path): Raw ACDC root holding `rgb_anon` and `gt_detection`.
        split (str): ACDC split to read, e.g. `val`.

    Returns:
        (dict[str, list[tuple[str, list[float]]]]): Boxes per image file name as (class name, [x1, y1, x2, y2]).
        (dict[str, tuple[int, int]]): Image sizes per file name, empty for images missing from the JSON.
    """
    boxes: dict[str, list[tuple[str, list[float]]]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    # prefer the per-condition files; the package also ships a combined `instancesonly_{split}_gt_detection.json`
    # holding the same annotations, and reading both would duplicate every box
    files = sorted(root.glob(f"gt_detection/*/*_{split}_gt_detection.json")) or sorted(
        root.glob(f"gt_detection/*_{split}_gt_detection.json")
    )
    for json_file in files:
        data = json.loads(json_file.read_text())
        categories = {c["id"]: str(c.get("name", "")).lower() for c in data.get("categories", [])}
        id_to_name = {img["id"]: Path(img["file_name"]).name for img in data.get("images", [])}
        for image in data.get("images", []):
            name = Path(image["file_name"]).name
            boxes.setdefault(name, [])
            if image.get("width") and image.get("height"):
                sizes[name] = (int(image["width"]), int(image["height"]))
        for annotation in data.get("annotations", []):
            name = id_to_name.get(annotation.get("image_id"))
            if name is None:
                continue
            label = ALIASES.get(categories.get(annotation.get("category_id"), ""))
            if label is None:
                continue
            x, y, w, h = annotation["bbox"][:4]
            boxes.setdefault(name, []).append((label, [x, y, x + w, y + h]))
    return boxes, sizes


def to_yolo_rows(entries: list[tuple[str, list[float]]], width: int, height: int, dropped: Counter) -> list[str]:
    """Convert absolute COCO boxes for one image into normalized YOLO label lines.

    Args:
        entries (list[tuple[str, list[float]]]): Class name and [x1, y1, x2, y2] per box.
        width (int): Image width in pixels.
        height (int): Image height in pixels.
        dropped (Counter): Accumulates boxes discarded as degenerate, keyed by class name.

    Returns:
        (list[str]): One `class cx cy w h` label line per kept box.
    """
    rows = []
    for name, (x1, y1, x2, y2) in entries:
        x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
        y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
        box_w, box_h = x2 - x1, y2 - y1
        if box_w <= 1 or box_h <= 1:
            dropped[name] += 1
            continue
        rows.append(
            f"{CLASSES.index(name)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{box_w / width:.6f} {box_h / height:.6f}"
        )
    return rows


def main(opt: argparse.Namespace) -> None:
    """Build the six-class YOLO detection layout from the ACDC detection annotations."""
    root, out = Path(opt.raw), Path(opt.out)
    rgb_roots = [p for p in root.rglob("rgb_anon") if p.is_dir()]
    assert rgb_roots, f"no rgb_anon folder found under {root} (expected {root}/rgb_anon and {root}/gt_detection)"

    images = sorted(rgb_roots[0].rglob(f"*/{opt.split}/*/*_rgb_anon.png"))
    assert images, f"no {opt.split} images found under {rgb_roots[0]}"
    boxes, sizes = load_annotations(root, opt.split)
    if not boxes:
        print(f"warning: no gt_detection JSON found for split '{opt.split}' under {root / 'gt_detection'}")

    dropped: Counter = Counter()
    manifest, unlabelled = [], 0
    (out / "images" / opt.split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / opt.split).mkdir(parents=True, exist_ok=True)

    for image in images:
        condition = next((c for c in CONDITIONS if c in image.parts), "unknown")
        entries = boxes.get(image.name)
        if entries is None:
            unlabelled += 1
            entries = []
        width, height = sizes.get(image.name, (0, 0))
        if not width or not height:
            shape = cv2.imread(str(image), cv2.IMREAD_UNCHANGED).shape
            height, width = shape[0], shape[1]
        rows = to_yolo_rows(entries, width, height, dropped)
        shutil.copy2(image, out / "images" / opt.split / image.name)
        (out / "labels" / opt.split / f"{image.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        manifest.append({"file": image.name, "condition": condition, "split": opt.split, "boxes": len(rows)})

    with open(out / "conditions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "condition", "split", "boxes"])
        writer.writeheader()
        writer.writerows(sorted(manifest, key=lambda r: r["file"]))

    per_condition = Counter(r["condition"] for r in manifest)
    print(f"images: {len(manifest)} -> {out} ({dict(sorted(per_condition.items()))})")
    print(f"boxes: {sum(r['boxes'] for r in manifest)}")
    print(f"images without annotations: {unlabelled}")
    print(f"dropped boxes (degenerate after clipping): {dict(dropped)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="datasets/raw/ACDC", help="raw ACDC root containing rgb_anon and gt_detection")
    parser.add_argument("--out", default="datasets/acdc6", help="output YOLO dataset root")
    parser.add_argument("--split", default="val", help="ACDC split to convert (val holds the labelled adverse frames)")
    main(parser.parse_args())
