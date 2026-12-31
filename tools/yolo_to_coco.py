"""Convert YOLO detection labels to COCO detection annotations.

Expected input layout:
  dataset/
    images/train/*.jpg
    images/val/*.jpg
    labels/train/*.txt
    labels/val/*.txt

Each YOLO label row must be: class_id x_center y_center width height,
where coordinates are normalized to [0, 1].
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from PIL import Image

try:
    import yaml
except ImportError:  # pragma: no cover - reported clearly in main
    yaml = None


HIXRAY_NAMES = [
    "Portable_Charger_1",
    "Portable_Charger_2",
    "Mobile_Phone",
    "Laptop",
    "Tablet",
    "Cosmetic",
    "Water",
    "Nonmetallic_Lighter",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="YOLO dataset root directory.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Dataset splits to convert, e.g. train val test.",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=None,
        help="Optional YOLO data.yaml. Its names field overrides the HiXray defaults.",
    )
    parser.add_argument(
        "--names",
        nargs="+",
        default=None,
        help="Optional class names. Overrides --data-yaml and HiXray defaults.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output annotation directory. Defaults to <root>/annotations.",
    )
    parser.add_argument(
        "--image-dir-name",
        default="images",
        help="Image directory name under root. Default: images.",
    )
    parser.add_argument(
        "--label-dir-name",
        default="labels",
        help="Label directory name under root. Default: labels.",
    )
    return parser.parse_args()


def load_names(args: argparse.Namespace) -> list[str]:
    if args.names:
        return args.names

    if args.data_yaml:
        if yaml is None:
            raise RuntimeError("PyYAML is required when --data-yaml is used.")
        with args.data_yaml.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data.get("names")
        if isinstance(names, dict):
            return [names[i] for i in sorted(names)]
        if isinstance(names, list):
            return names
        raise ValueError(f"No valid names field found in {args.data_yaml}")

    return HIXRAY_NAMES


def iter_images(image_dir: Path) -> Iterable[Path]:
    for path in sorted(image_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def convert_split(root: Path, split: str, names: list[str], args: argparse.Namespace) -> dict:
    image_dir = root / args.image_dir_name / split
    label_dir = root / args.label_dir_name / split
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    images = []
    annotations = []
    ann_id = 1

    for image_id, image_path in enumerate(iter_images(image_dir), start=1):
        with Image.open(image_path) as img:
            width, height = img.size

        rel_name = image_path.relative_to(image_dir).as_posix()
        images.append(
            {
                "id": image_id,
                "file_name": rel_name,
                "width": width,
                "height": height,
            }
        )

        label_path = label_dir / image_path.relative_to(image_dir).with_suffix(".txt")
        if not label_path.exists():
            continue

        with label_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"{label_path}:{line_no} expected 5 values, got {len(parts)}")

                cls, x_center, y_center, box_w, box_h = map(float, parts)
                category_id = int(cls)
                if category_id < 0 or category_id >= len(names):
                    raise ValueError(
                        f"{label_path}:{line_no} class {category_id} outside [0, {len(names) - 1}]"
                    )

                abs_w = box_w * width
                abs_h = box_h * height
                x_min = (x_center * width) - abs_w / 2
                y_min = (y_center * height) - abs_h / 2
                x_min = max(0.0, min(float(width), x_min))
                y_min = max(0.0, min(float(height), y_min))
                abs_w = max(0.0, min(float(width) - x_min, abs_w))
                abs_h = max(0.0, min(float(height) - y_min, abs_h))
                if abs_w <= 0 or abs_h <= 0:
                    continue

                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": category_id,
                        "bbox": [x_min, y_min, abs_w, abs_h],
                        "area": abs_w * abs_h,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": name, "supercategory": "prohibited_item"} for i, name in enumerate(names)],
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_dir = (args.output_dir or root / "annotations").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    names = load_names(args)

    for split in args.splits:
        coco = convert_split(root, split, names, args)
        output_path = output_dir / f"instances_{split}.json"
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(coco, f, ensure_ascii=False)
        print(
            f"{split}: {len(coco['images'])} images, "
            f"{len(coco['annotations'])} annotations -> {output_path}"
        )


if __name__ == "__main__":
    main()
