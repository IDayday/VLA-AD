"""Resolve the shared NAVTEST split and complete NAVHARD mapping groups."""

import json
from pathlib import Path


V2_ROOT = Path("/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation")
MANIFEST = V2_ROOT / "resources/DATA.json"
NAVHARD = V2_ROOT / "resources/NAVHARD_CASES.json"


def navtest_cases(manifest, tokens):
    data = json.loads(manifest.read_text())
    target = set(tokens)
    cases = {row["token"]: row for i in data["indices"]["TEST"] if (row := data["rows"][i])["token"] in target}
    if set(cases) != target:
        raise ValueError(f"Requested tokens absent from navtest: {target - set(cases)}")
    return [cases[token] for token in tokens]


def navhard_cases(groups):
    data = json.loads(NAVHARD.read_text())
    mapping = {row[0]: row for row in data["mapping"]}
    cases = {case["token"]: case for case in data["cases"]}
    missing = set(groups) - mapping.keys()
    if missing:
        raise ValueError(f"Unknown NAVHARD first-stage group identifiers: {missing}")
    tokens = [token for group in groups for token in group_tokens(mapping[group])]
    result = []
    data_root = Path("/mnt/data/navsim")
    for token in tokens:
        case = cases[token]
        if case["synthetic"]:
            case = {**case, "raw_path": case["source_metadata"], "frame_index": None,
                    "sensor_root": str(data_root / "navhard_two_stage/sensor_blobs")}
        else:
            case = {**case, "sensor_root": str(data_root / "test_sensor_blobs/test")}
        result.append(case)
    return result


def group_tokens(row):
    current, previous, pairs = row
    return [current, previous, *(token for pair in pairs for token in pair)]


def navhard_mapping(tokens):
    tokens = set(tokens)
    groups = {}
    for row in json.loads(NAVHARD.read_text())["mapping"]:
        members = set(group_tokens(row))
        if tokens & members:
            if not members <= tokens:
                raise ValueError(f"Incomplete NAVHARD group {row[0]}: missing {members - tokens}")
            groups[(row[0], row[1])] = [tuple(pair) for pair in row[2]]
    coverage = {token for anchors, pairs in groups.items() for token in group_tokens((*anchors, pairs))}
    if tokens != coverage:
        raise ValueError(f"Tokens outside NAVHARD mapping: {tokens - coverage}")
    return groups
