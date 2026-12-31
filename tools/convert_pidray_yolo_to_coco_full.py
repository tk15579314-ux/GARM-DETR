import json
from pathlib import Path
from PIL import Image

CLASSES = [
    "Baton", "Pliers", "Hammer", "Powerbank", "Scissors", "Wrench",
    "Gun", "Bullet", "Sprayer", "Handcuffs", "Knife", "Lighter"
]

def convert_split(root, split, out_json):
    root = Path(root)
    img_dir = root / "images" / split
    label_dir = root / "labels" / split
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    ann_id = 1
    img_id = 1

    img_files = sorted(
        list(img_dir.glob("*.jpg")) +
        list(img_dir.glob("*.jpeg")) +
        list(img_dir.glob("*.png")) +
        list(img_dir.glob("*.bmp"))
    )

    print(f"[{split}] images found: {len(img_files)}")

    for idx, img_path in enumerate(img_files, 1):
        if idx % 5000 == 0:
            print(f"[{split}] processed {idx}/{len(img_files)}")

        with Image.open(img_path) as im:
            width, height = im.size

        images.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": width,
            "height": height
        })

        label_path = label_dir / (img_path.stem + ".txt")
        if label_path.exists():
            with open(label_path, "r", encoding="utf-8") as f:
                lines = [x.strip() for x in f.readlines() if x.strip()]

            for line in lines:
                parts = line.split()
                if len(parts) < 5:
                    continue

                cls = int(float(parts[0]))
                if not 0 <= cls < len(CLASSES):
                    raise ValueError(f"{label_path}: invalid class index {cls}")
                xc, yc, bw, bh = map(float, parts[1:5])

                x = (xc - bw / 2.0) * width
                y = (yc - bh / 2.0) * height
                w = bw * width
                h = bh * height

                x = max(0.0, min(x, width - 1.0))
                y = max(0.0, min(y, height - 1.0))
                w = max(0.0, min(w, width - x))
                h = max(0.0, min(h, height - y))

                if w <= 1 or h <= 1:
                    continue

                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0
                })
                ann_id += 1

        img_id += 1

    categories = [
        {"id": i, "name": name, "supercategory": "prohibited_item"}
        for i, name in enumerate(CLASSES)
    ]

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco, f)

    print(f"[{split}] saved to: {out_json}")
    print(f"[{split}] images: {len(images)}, annotations: {len(annotations)}")


if __name__ == "__main__":
    src_root = "./dataset/pidray_yolo"
    out_root = "./dataset/pidray/annotations"

    convert_split(src_root, "train", f"{out_root}/instances_train.json")
    convert_split(src_root, "val", f"{out_root}/instances_val.json")
