import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import src
from src.core import YAMLConfig


HIXRAY_CLASSES = [
    "Portable_Charger_1",
    "Portable_Charger_2",
    "Mobile_Phone",
    "Laptop",
    "Tablet",
    "Cosmetic",
    "Water",
    "Nonmetallic_Lighter",
]


def load_model(config_path, checkpoint_path, device):
    cfg = YAMLConfig(config_path, resume=checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
    else:
        state = checkpoint["model"]

    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    model = Model().to(device)
    model.eval()

    return cfg, model


def main(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is not available: {device}")
    if getattr(src, "data", None) is None:
        raise ImportError(
            "Per-class evaluation requires src.data, but this repository does not contain "
            "the data package. Restore the dataset/evaluator modules before running this tool."
        )

    cfg, model = load_model(args.config, args.resume, device)

    val_loader = cfg.val_dataloader
    coco_gt = val_loader.dataset.coco

    results = []

    with torch.inference_mode():
        for i, (samples, targets) in enumerate(val_loader):
            samples = samples.to(device)

            orig_target_sizes = torch.stack(
                [t["orig_size"] for t in targets], dim=0
            ).to(device)

            outputs = model(samples, orig_target_sizes)
            labels, boxes, scores = outputs

            for batch_idx in range(len(targets)):
                image_id = int(targets[batch_idx]["image_id"].item())

                cur_labels = labels[batch_idx].detach().cpu().numpy()
                cur_boxes = boxes[batch_idx].detach().cpu().numpy()
                cur_scores = scores[batch_idx].detach().cpu().numpy()

                for label, box, score in zip(cur_labels, cur_boxes, cur_scores):
                    if score < args.score_thr:
                        continue

                    x1, y1, x2, y2 = box.tolist()
                    w = max(0.0, x2 - x1)
                    h = max(0.0, y2 - y1)

                    results.append(
                        {
                            "image_id": image_id,
                            "category_id": int(label),
                            "bbox": [x1, y1, w, h],
                            "score": float(score),
                        }
                    )

            if args.log_step > 0 and (i + 1) % args.log_step == 0:
                print(f"Processed {i + 1}/{len(val_loader)} batches")

    os.makedirs(args.output_dir, exist_ok=True)
    pred_json = os.path.join(args.output_dir, args.output_name)

    with open(pred_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)

    print(f"Saved predictions to: {pred_json}")
    print(f"Total predictions: {len(results)}")

    if not results:
        print("No predictions above score threshold; skip COCO per-class AP.")
        return

    coco_dt = coco_gt.loadRes(pred_json)

    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    precisions = coco_eval.eval["precision"]
    # precision shape:
    # [TxRxKxAxM]
    # T: IoU thresholds
    # R: recall thresholds
    # K: categories
    # A: area ranges
    # M: max detections

    cat_ids = coco_gt.getCatIds()
    cats = coco_gt.loadCats(cat_ids)

    print("\nPer-class AP@[0.50:0.95]:")
    per_class = []

    for k, cat in enumerate(cats):
        # area all = 0, maxDets=100 is index -1
        precision = precisions[:, :, k, 0, -1]
        precision = precision[precision > -1]

        ap = np.mean(precision) if precision.size else float("nan")

        cat_id = cat["id"]
        if 0 <= cat_id < len(HIXRAY_CLASSES):
            name = HIXRAY_CLASSES[cat_id]
        else:
            name = cat.get("name", f"class_{cat_id}")

        per_class.append((cat_id, name, ap))
        print(f"{cat_id:2d}  {name:24s}  AP={ap:.4f}")

    result_txt = os.path.join(args.output_dir, args.output_name.replace(".json", "_per_class.txt"))
    with open(result_txt, "w", encoding="utf-8") as f:
        f.write("Per-class AP@[0.50:0.95]\n")
        for cat_id, name, ap in per_class:
            f.write(f"{cat_id}\t{name}\t{ap:.6f}\n")

    print(f"\nSaved per-class AP to: {result_txt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("-d", "--device", type=str, default="cuda:0")
    parser.add_argument("--score-thr", type=float, default=0.001)
    parser.add_argument("--output-dir", type=str, default="output/per_class_eval")
    parser.add_argument("--output-name", type=str, default="predictions.json")
    parser.add_argument("--log-step", type=int, default=100)

    args = parser.parse_args()
    main(args)
