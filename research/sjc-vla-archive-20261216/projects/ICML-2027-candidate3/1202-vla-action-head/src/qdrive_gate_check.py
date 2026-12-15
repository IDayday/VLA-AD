from pathlib import Path
import json
import numpy as np
from qdrive_prefix_loader import QDriveFeatureStore
from pack_labels import atomic_json
ROOT=Path(__file__).resolve().parents[1]
current=QDriveFeatureStore(ROOT/'runs/qdrive-gate/TRAIN-20k',allow_partial=True)
original=QDriveFeatureStore(ROOT/'cache/qdrive_prefix-fixture/TRAIN-20k',allow_partial=True)
comparisons=[]
for token in original.tokens:
    first=original[token];second=current[token]
    u=first['prefix'].astype(np.float32);v=second['prefix'].astype(np.float32)
    fraction=float(np.linalg.norm(u-v)/np.linalg.norm(u))
    if fraction>.015 or not np.array_equal(first['aux'],second['aux']):raise ValueError(f'Qwen DSW/DLC difference {token}')
    comparisons.append({'token':token,'relative_l2':fraction,'max_abs':float(np.abs(u-v).max())})
if len(current)!=64 or not comparisons:raise RuntimeError('Incomplete comparison')
atomic_json(ROOT/'runs/qdrive-gate/PASS.json',{'status':'PASS','rows':len(current),'comparisons':comparisons})
