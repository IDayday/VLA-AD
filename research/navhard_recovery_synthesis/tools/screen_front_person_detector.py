#!/usr/bin/env python3
"""Exploratory person-miss screen; a negative result never certifies absence."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.ops import nms
from torchvision.transforms.functional import pil_to_tensor

SOURCES = {
    "be72645dc38f5056": "/mnt/navsim/trainval_sensor_blobs/trainval/2021.10.05.06.57.40_veh-50_01658_01796/CAM_F0/c5f764e0323c5e61.jpg",
    "d2555081410e5cb8": "/mnt/navsim/trainval_sensor_blobs/trainval/2021.10.05.07.49.39_veh-52_00563_00680/CAM_F0/0da8c6ece37e53a7.jpg",
    "4663427b76535770": "/mnt/navsim/trainval_sensor_blobs/trainval/2021.10.11.05.34.05_veh-50_01718_02261/CAM_F0/5d50655fe7cf504e.jpg",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def starts(size, tile=768, stride=576):
    if size <= tile:
        return [0]
    return sorted(set(list(range(0, size - tile + 1, stride)) + [size - tile]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.20)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    report = {"scope": "exploratory COCO person detector; false negatives and false positives expected; no absence or training admission proof", "weights_sha256": sha(args.weights), "threshold": args.threshold, "sources": []}
    for key, path in SOURCES.items():
        im = Image.open(path).convert("RGB")
        w, h = im.size
        boxes, scores, origins = [], [], []
        windows = [(0, 0, w, h, "full")] + [(x, y, min(x + 768, w), min(y + 768, h), "tile") for y in starts(h) for x in starts(w)]
        with torch.inference_mode():
            for x0, y0, x1, y1, kind in windows:
                tensor = pil_to_tensor(im.crop((x0, y0, x1, y1))).float().div_(255)
                result = model([tensor])[0]
                for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
                    if int(label) == 1 and float(score) >= args.threshold:
                        boxes.append([float(box[0]) + x0, float(box[1]) + y0, float(box[2]) + x0, float(box[3]) + y0])
                        scores.append(float(score))
                        origins.append(kind)
        keep = nms(torch.tensor(boxes), torch.tensor(scores), 0.5).tolist() if boxes else []
        annotated = im.copy()
        draw = ImageDraw.Draw(annotated)
        detections = []
        for i in keep:
            box, score = boxes[i], scores[i]
            draw.rectangle(box, outline="red", width=3)
            draw.text((box[0], max(0, box[1]-16)), f"person {score:.2f}", fill="red")
            detections.append({"xyxy": box, "score": score, "source_window": origins[i]})
        annotated.save(out / f"{key}_detections.jpg", quality=92)
        report["sources"].append({"scene": key, "source": path, "source_sha256": sha(path), "image_size": [w, h], "windows": len(windows), "detections": detections})
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
