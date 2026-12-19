"""Verify the Navtrainval release and compute exact counts in the published supervision index."""

from pathlib import Path
import os, collections, json, csv, concurrent.futures as cf
import numpy as np

P = Path(__file__).resolve().parent
R = P.parent
D = Path(os.environ["DRIVE_STA_ROOT"])
T = D / "data/indexes/research/chainflow_feedback_v2/targets32/index.json"


def write(h, d):
    f = P / h
    q = f.with_suffix(".tmp")
    q.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    q.replace(f)


def read(p):
    return json.loads(p.read_bytes())


def tokens():
    return [
        t
        for t in csv.DictReader((D / "manifests/scene_to_shard.csv").open())
        if t["dataset"] == "navtrainval"
    ]
