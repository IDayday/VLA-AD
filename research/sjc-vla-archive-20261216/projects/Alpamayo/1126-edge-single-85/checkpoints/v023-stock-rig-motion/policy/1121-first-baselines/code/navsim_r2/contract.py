"""Pinned assets and scene identities for NAVSIM baseline evaluation."""

import errno
import json
import os
from pathlib import Path
from time import sleep
from uuid import uuid4


TASK = Path(__file__).resolve().parents[2]
PROJECT = TASK.parent
RECOG = PROJECT.parent / "ReCogDrive"
V2_RUN = RECOG / "1102-navsim_v2_epdms_evaluation"
V1_RUN = RECOG / "1015-query_fp32_baseline"
WORK = TASK / "work/navsim"
DATA = V2_RUN / "resources/DATA.json"
NAVHARD = V2_RUN / "resources/NAVHARD_CASES.json"
V2 = V2_RUN / "vendor/navsim_v2"
MODELS = ("1.5", "edge-single")
SEEDS = (20261121, 20261122, 20261123)
COUNTS = {"TEST": 12146, "TRAIN": 85813, "TUNE": 17475}
NAVHARD_COUNT = 5912
TRANSIENT_IO = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}


def retry(operation):
    for attempt in range(7):
        try:
            return operation()
        except OSError as error:
            if error.errno not in TRANSIENT_IO or attempt == 6:
                raise
            sleep(min(2, 0.1 * 2**attempt))


def read(path):
    return json.loads(retry(Path(path).read_text))


def write(path, payload):
    path = Path(path)
    retry(lambda: path.parent.mkdir(parents=True, exist_ok=True))
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    payload_text = json.dumps(payload, allow_nan=False) + "\n"
    try:
        retry(lambda: temp.write_text(payload_text))
        try:
            retry(lambda: os.replace(temp, path))
        except FileNotFoundError:
            if retry(path.read_text) != payload_text:
                raise
    finally:
        retry(lambda: temp.unlink(missing_ok=True))


def population():
    data = read(DATA)
    tokens = set()
    for split, count in COUNTS.items():
        rows = []
        for index in data["indices"][split]:
            row = data["rows"][index]
            if row["global_index"] != index or row["token"] in tokens:
                raise ValueError(f"Corrupt split identity at {split} index {index}")
            tokens.add(row["token"])
            rows.append({k: row[k] for k in ("token", "log_name", "raw_path", "sensor_root",
                                            "frame_index", "metric_cache")})
        if len(rows) != count:
            raise ValueError(f"Unexpected {split} population size")
        yield split, sorted(rows, key=lambda row: (row["log_name"], row["frame_index"]))
    if len(tokens) != len(data["rows"]):
        raise ValueError("NAVSIM manifest has unassigned rows")


def navhard_population():
    data = read(NAVHARD)
    rows = []
    for case in data["cases"]:
        synthetic = case["synthetic"]
        if synthetic:
            raw_path, index = case["source_metadata"], -1
            root = "/mnt/data/navsim/navhard_two_stage/sensor_blobs"
        else:
            raw_path, index = case["raw_path"], case["frame_index"]
            root = "/mnt/data/navsim/test_sensor_blobs/test"
        rows.append({"token": case["token"], "log_name": case["log_name"], "raw_path": raw_path,
                     "frame_index": index, "sensor_root": root, "navhard": True, "synthetic": synthetic,
                     "history_frame_tokens": case["history_frame_tokens"]})
    if (len({r["token"] for r in rows}) != len(rows) or len(rows) != NAVHARD_COUNT
            or sum(r["synthetic"] for r in rows) != 5462 or len(data["mapping"]) != 225):
        raise ValueError("NAVHARD coverage differs from the frozen official mapping")
    return sorted(rows, key=lambda row: (row["log_name"], row["raw_path"], row["frame_index"]))
