"""Paths and persisted task artifacts shared by training and evaluation."""
import hashlib
import json
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
BATCH4 = PROJECT / "1127-batch4-edge-navsim-posttraining"
RECOG = PROJECT.parent / "ReCogDrive"
DRIVOR = RECOG / "1028-drivor_batch1/upstream/DrivoR"
V2_RUN = RECOG / "1102-navsim_v2_epdms_evaluation"
SCORING = PROJECT / "1121-first-baselines/code/navsim_r2"
CHECKPOINT = PROJECT / "1210-edge-navsim-llm-only/stage7/extension/formal/train/checkpoint-11095"
V1_TRAIN_CACHE = Path("/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/navsim/exp/metric_cache_train")
SPLITS = {
    "TRAIN": ROOT / "work/index/TRAIN.json",
    "TEST": BATCH4 / "selection/index/TEST.json",
}
TRAIN_SCENES = 103288
BATCH_SIZE = 64
TRAIN_EPOCHS = 10
TRAIN_SEED = 2
PREVIOUS = PROJECT / "1214-batch2-edge-navsim-drivor"
TEST_LABELS = PROJECT / "1213-batch1-edge-navsim-drivor/work/data/TEST"
GROUPS = ("g2", "g2v2")
V2_GROUPS = frozenset(("g2v2",))
EVAL_SEED = 20261122


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)
