"""Stage all baseline IDs, protocol resources and the inference reuse map."""

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from batch_contract import (
    ALPA_POPULATION, ALPAMAYO, BASELINE, COUNTS, HEADS, HUG_POPULATION, INTEGRATION, MANIFEST,
    NAVHARD, NAV_ROOT, RESOURCES, SEEDS, WEIGHTS, encode, read, sha256, write,
)
from navsim_inputs import group_tokens, navhard_cases


def signature(case):
    # SDK versions share the exact same official scene manifest. NAVHARD original
    # observations can reuse the same source rows if their token order agrees.
    return case["raw_path"], case["sensor_root"], case.get("frame_index"), case["token"]


def build():
    source = read(MANIFEST)
    hard_source = read(NAVHARD)
    groups = {row[0]: row for row in hard_source["mapping"]}
    if len(groups) != 225:
        raise ValueError("Expected the official 225 NAVHARD groups")
    hard = navhard_cases(list(groups))
    if Counter(row["synthetic"] for row in hard) != {False: 450, True: 5462}:
        raise ValueError("Unexpected NAVHARD first/second-stage population")
    nav = {}
    inference = {}
    for split, count in COUNTS.items():
        rows = hard if split == "NAVHARD" else [
            source["rows"][index] for index in source["indices"][split]]
        nav[split] = []
        if len(rows) != count or len({row["token"] for row in rows}) != count:
            raise ValueError(f"Unexpected population for {split}")
        for row in rows:
            identity = signature(row)
            query = hashlib.sha256(encode(identity)).hexdigest()[:32]
            case = {k: row[k] for k in ("raw_path", "sensor_root", "frame_index", "token", "log_name")}
            if split == "NAVHARD":
                case.update(synthetic=row["synthetic"], history_frame_tokens=row["history_frame_tokens"])
            saved = inference.setdefault(query, {**case, "splits": []})
            if signature(saved) != identity:
                raise ValueError(f"Conflicting source identity for {query}")
            if "history_frame_tokens" in case:
                if saved.setdefault("history_frame_tokens", case["history_frame_tokens"]) != case["history_frame_tokens"]:
                    raise ValueError(f"Inconsistent history for {query}")
            saved["splits"].append(split)
            cache2 = NAV_ROOT / ("metric_cache_navhard_v2" if split == "NAVHARD" else "metric_cache_v2")
            nav[split].append({"token": row["token"], "query": query, "log_name": row["log_name"],
                               "cache_v1": row.get("metric_cache") if split != "NAVHARD" else None,
                               "cache_v2": str(cache2 / row["log_name"] / "unknown" /
                                               row["token"] / "metric_cache.pkl")})

    hugs = read(HUG_POPULATION)
    if len({row["scenario_id"] for row in hugs}) != len(hugs) or len(hugs) != 436:
        raise ValueError("Unexpected HUGSIM population")
    with ALPA_POPULATION.open(newline="") as stream:
        alpa = list(csv.DictReader(stream))
    if len({row["clip_id"] for row in alpa}) != len(alpa) or len(alpa) != 875:
        raise ValueError("Unexpected AlpaSim eval875 population")
    for row in hugs:
        if sha256(row["source"]["path"]) != row["source"]["sha256"]:
            raise ValueError(f"Unexpected HUGSIM scenario content: {row['scenario_id']}")
    alpa_root = ALPAMAYO / "public/datasets/NuRec-26.01/all-usdzs"
    for row in alpa:
        path = alpa_root / (row["uuid"] + ".usdz")
        if path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"NuRec asset size mismatch: {path}")

    write(RESOURCES / "nav-queries.json", inference)
    write(RESOURCES / "nav-scoring.json", nav)
    write(RESOURCES / "navhard-mapping.json", groups)
    write(RESOURCES / "hugsim.json", hugs)
    write(RESOURCES / "alpasim.json", alpa)
    return {"predictions_per_seed_head": len(inference), "nav_coverage": COUNTS,
            "navhard_original_reused": sum(len(case["splits"]) > 1 for case in inference.values()),
            "nav_predictions_total": len(inference) * len(SEEDS) * len(HEADS),
            "representation_max_unique": COUNTS["TRAIN"] + COUNTS["TUNE"],
            "hugsim_rollouts": len(hugs) * len(SEEDS) * len(HEADS),
            "alpasim_rollouts": len(alpa) * len(SEEDS) * len(HEADS)}


def weight_check():
    manifest = read(WEIGHTS / "manifest.json")
    verified = {}
    for row in manifest["files"]:
        name = row["path"]
        file = WEIGHTS / name
        if file.stat().st_size != row["size"]:
            raise ValueError(f"Weight file has an unexpected size: {file}")
        digest = sha256(file)
        if "lfs" in row:
            if digest != row["lfs"]["oid"]:
                raise ValueError(f"Weight file digest mismatch: {file}")
        else:
            blob = hashlib.sha1(f"blob {row['size']}\0".encode() + file.read_bytes()).hexdigest()
            if blob != row["oid"]:
                raise ValueError(f"Config file digest mismatch: {file}")
        verified[name] = digest
    write(RESOURCES / "weight-check.json", {"revision": manifest["revision"], "sha256": verified})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    if args.weights:
        weight_check()
        return
    assets = build()
    sources = [MANIFEST, NAVHARD, HUG_POPULATION, ALPA_POPULATION, WEIGHTS / "manifest.json",
               NAV_ROOT / "resources/SOURCE.json", INTEGRATION / "code/requirements.txt",
               *sorted((BASELINE / "config/1.5").glob("*.yaml"))]
    write(RESOURCES / "asset-binding.json", {**assets, "source_sha256": {str(p): sha256(p) for p in sources}})
    print(assets, flush=True)


if __name__ == "__main__":
    main()
