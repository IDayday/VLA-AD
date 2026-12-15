"""Run the author checkpoint on one JPEG with the DSW PPU."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from framing.composition import load_unic, normalize_frame


def main():
    assets = Path(__file__).resolve().parent / "artifacts" / "unic"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=assets / "sample.jpg")
    options = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    assert torch.cuda.is_available(), "The DSW PPU is unavailable"

    model, postprocess, _ = load_unic(assets, device)
    print("Official checkpoint loaded with strict=True", flush=True)

    jpeg = np.frombuffer(options.image.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    assert image is not None, "Could not decode the JPEG sample"
    height, width = image.shape[:2]
    rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    resized = TF.resize(rgb, 864, max_size=13330)
    frame = normalize_frame(resized).to(device)

    with torch.inference_mode():
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = model([frame], True, "soft")
        torch.cuda.synchronize()
        forward_ms = (time.perf_counter() - start) * 1000
        sizes = torch.tensor([[height, width]], device=device)
        origin = torch.zeros((1, 4), device=device)
        boxes = postprocess(result, sizes, origin)[0]["boxes"]

    assert result["pred_boxes"].is_cuda and boxes.is_cuda
    assert boxes.shape == (5, 4) and torch.isfinite(boxes).all()
    assert (boxes[:, 2:] > boxes[:, :2]).all(), "Invalid bounding box dimensions"
    print(json.dumps({
        "device": torch.cuda.get_device_name(device),
        "input_hw": [height, width],
        "model_input_hw": list(frame.shape[-2:]),
        "pred_boxes_shape": list(result["pred_boxes"].shape),
        "top5_xyxy": boxes.cpu().tolist(),
        "first_forward_ms": round(forward_ms, 1),
    }), flush=True)


if __name__ == "__main__":
    main()
