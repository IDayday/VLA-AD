"""Build a source-only, recording-checked SimScale roster from local manifests."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np

HOME = Path(__file__).resolve().parents[1]
ORIGINAL = HOME.parent / "1202-vla-action-head"
DATASET = Path("/mnt/data/simscale/dataset")
COHORT = HOME / "inputs/simscale"
CORPUS = ORIGINAL / "runtime/corpus-raw"
NAV_BIND = Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline/resources/nav-scoring.json")
FAMILIES = {"pdm": 96000, "recovery": 38000}
CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_L2", "CAM_R2")


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    scratch = path.with_name(f".{path.name}.{os.getpid()}")
    scratch.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    scratch.replace(path)


def recording(log):
    match = re.match(r"\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}_veh-\d+", log)
    if not match:
        raise ValueError(f"Unrecognized recording key: {log}")
    return match.group()


def keyed(value):
    return sha256(("candidate4-simscale-v1:" + value).encode()).digest()


def source_parents():
    eligible = {}
    for split in ("TRAIN", "TUNE"):
        keys = np.load(CORPUS / split / "token.npy", allow_pickle=False).astype(str)
        logs = np.load(CORPUS / split / "session.npy", allow_pickle=False).astype(str)
        if len(set(keys)) != len(keys) or set(keys) & set(eligible):
            raise ValueError("Ambiguous real training parents")
        eligible.update({x:(recording(y),split) for x,y in zip(keys, logs, strict=True)})
    if len(eligible) != 103288:
        raise ValueError("Unexpected real NAVTRAIN roster")
    public = read(NAV_BIND)
    ns = read(ORIGINAL / "runtime/edge-external/navsafe/freeze.json")["rows"]
    protected = {recording(v["log_name"]) for split in ("TEST", "NAVHARD") for v in public[split]}
    protected.update(recording(v["source_recording"]) for v in ns)
    tokens = {v["token"] for split in ("TEST", "NAVHARD") for v in public[split]}
    tokens.update(v["token"] for v in ns)
    return {k:v for k,v in eligible.items() if k not in tokens and v[0] not in protected}, protected, tokens


def roster(shards):
    pmap, held_logs, held_tokens = source_parents()
    data = []
    provenance = {}
    for family, limit in FAMILIES.items():
        selected = []
        for index in range(5):
            sub = f"synthetic_reaction_{family}_v1.0-{index}"
            log_path = DATASET / "navsim_logs" / sub
            image_path = DATASET / "sensor_blobs" / sub
            sources = list((DATASET / "manifests" / sub).glob("*_hist.json"))
            if len(sources) != 1:
                raise ValueError(f"Missing exact SimScale histories manifest {sub}")
            raw = sources[0].read_bytes()
            children = {token for chunk in json.loads(raw).values() for token in chunk if token.split("-")[0] in pmap}
            verified_names = []
            for file in log_path.iterdir():
                if file.suffix != ".pkl":
                    continue
                first, parent, variant = file.stem.rsplit("-", 2)
                child = parent+"-"+variant
                if child not in children:
                    continue
                log, real_split = pmap[parent]
                if recording(first) != log:
                    raise ValueError(f"Training parent and simulation recording differ: {file}")
                verified_names.append({"raw_path":str(file), "sensor_root":str(image_path), "frame_index":3,
                                       "child":child, "parent":parent, "recording":log,
                                       "family":family, "round":index, "real_split":real_split,
                                       "id":sub+"/"+child})
            if len({x["child"] for x in verified_names}) != len(verified_names):
                raise ValueError(f"Ambiguous child identities in {sub}")
            verified_names.sort(key=lambda x:keyed(x["id"]))
            provenance[sub] = {"history_manifest":str(sources[0]),"history_sha256":sha256(raw).hexdigest(),
                               "valid_parent_filenames":len(verified_names),
                               "manifest_eligible":len(children)}
            selected.extend(verified_names[:max(0,limit-len(selected))])
            print(sub, len(verified_names), len(selected), flush=True)
            if len(selected) == limit:
                break
        if len(selected) != limit:
            raise ValueError(f"Unable to identify {limit} source-only {family} examples")
        data.extend(selected)
    data.sort(key=lambda x:keyed(x["id"]+"/shard"))
    assert len({x["id"] for x in data}) == len(data)
    assert not {x["recording"] for x in data} & held_logs
    assert not {x["parent"] for x in data} & held_tokens
    counts = dict(Counter(x["family"] for x in data))
    for i in range(shards):
        write(COHORT / f"shard-{i:02}.json",data[i::shards])
    write(COHORT / "manifest.json",{"rows":len(data),"by_family":counts,"parent_recordings":len({x["recording"] for x in data}),
                                  "shards":shards,"recording_overlap":0,"parent_token_overlap":0,
                                  "source_history":provenance,"raw_subset_check_completed":False})
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=16)
    roster(parser.parse_args().shards)
