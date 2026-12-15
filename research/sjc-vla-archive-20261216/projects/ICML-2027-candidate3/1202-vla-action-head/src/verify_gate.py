"""Check all DLC ranks and independently compare common DSW and DLC samples."""
from pathlib import Path
import json
import numpy as np

from vlm_loader import VLMTrainingDataset

root = Path(__file__).resolve().parents[1]
smoke = VLMTrainingDataset(root / "cache/vlm-smoke/TRAIN", allow_partial=True)
dlc = VLMTrainingDataset(root / "runs/encoder-gate")
source = {}
for feature, target in smoke:
    source[feature["token"]] = (feature, target)
errors = []
for feature, target in dlc:
    if feature["token"] in source:
        old, y = source[feature["token"]]
        x, z = np.array(feature["prefix"], dtype=np.float32), np.array(old["prefix"], dtype=np.float32)
        if not np.allclose(feature["aux"], old["aux"]) or not np.allclose(target, y):
            raise ValueError("DSW and DLC state or training targets differ")
        errors.append({"token":feature["token"],"max":float(np.abs(x-z).max()),
                       "relative_rms":float(np.linalg.norm(x-z)/max(np.linalg.norm(z),1e-6))})
if not errors or max(x["relative_rms"] for x in errors)>0.015:
    raise ValueError(f"DSW/DLC prefix disagreement {errors}")
receipt={"rows":len(dlc),"dsw_comparisons":errors,"status":"PASS"}
(root/"runs/encoder-gate/PASS.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt),flush=True)
