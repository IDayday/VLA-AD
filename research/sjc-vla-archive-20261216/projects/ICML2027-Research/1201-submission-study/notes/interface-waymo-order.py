"""Permute raw anchor order independently by scene and refit every registered method."""

import importlib.util
import json
from pathlib import Path

from interface_waymo_split import OUT, VALIDATION, digest, read


spec = importlib.util.spec_from_file_location("predict", Path(__file__).with_name("interface-waymo-predict.py"))
predict = importlib.util.module_from_spec(spec)
spec.loader.exec_module(predict)


def permuted_read(path):
    source = read(path)
    if path == VALIDATION / "labels.json":
        for key, row in source.items():
            indices = sorted(range(3), key=lambda i: digest(f"waymo-permutation-audit|{key}|{i}"))
            row["references"] = [row["references"][i] for i in indices]
            row["scores"] = [row["scores"][i] for i in indices]
    return source


if __name__ == "__main__":
    predict.read = permuted_read
    alternative = predict.predictions()
    original = read(OUT / "predictions.json")
    assert all(i["frame"] == j["frame"] and i["target"] == j["target"]
               for i, j in zip(original, alternative, strict=True))
    changes = {
        method: max(abs(i["predictions"][method] - j["predictions"][method])
                    for i, j in zip(original, alternative, strict=True))
        for method in alternative[0]["predictions"]
    }
    assert changes["original_slot_mean"] > 0
    assert all(value == 0 for method, value in changes.items() if method != "original_slot_mean")
    receipt = {"frames": len(original), "all_targets_equal": True, "max_prediction_delta": changes}
    (OUT / "order-permutation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)
