"""Verify all labeled frames against official indexed TFRecords and prepare causal observations."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sys

from common import CACHE, DATA, FRONT, RUNTIME, TEAM, bind, once, read

sys.path.insert(0, str(TEAM))
from prepare import materialize, read_at, split_key, valid_refs


def prepare():
    category_path = DATA / "val_sequence_name_to_scenario_cluster.json"
    acquisition = TEAM / "work/acquisition/verified-validation.json"
    indexes = sorted((TEAM / "work/frame-index").glob("*.json"))
    entries = {}
    scenes = set()
    rated = []
    for index in indexes:
        shard = DATA / index.stem
        block = read(index)
        stat = shard.stat()
        if block["identity"] != [stat.st_size, stat.st_mtime_ns]:
            raise ValueError(f"Official index no longer binds {shard}")
        for key, offset, status in block["entries"]:
            if key in entries:
                raise ValueError(f"Duplicate frame {key}")
            entries[key] = shard, offset, status
            scenes.add(split_key(key)[0])
            if status:
                rated.append(key)
    categories = read(category_path)
    if len(indexes) != 93 or set(categories) != scenes or len(rated) != 479:
        raise ValueError("Official validation dataset coverage differs")
    inherited = set(read(CACHE / "target_ids.json"))
    if len(inherited) != 478 or not inherited < set(rated):
        raise ValueError("Unexpected team observations")
    missing = sorted(set(rated) - inherited)
    for target in missing:
        scene, end = split_key(target)
        window = [key for key in entries if split_key(key)[0] == scene
                  and end - 20 <= split_key(key)[1] <= end]
        window.sort(key=lambda key: split_key(key)[1])
        folder = RUNTIME / "recovered"
        folder.mkdir(parents=True, exist_ok=True)
        materialize(target, window, entries, folder, False, None)

    def evaluate(key):
        source = entries[key]
        frame = read_at(source, key)
        directory = (CACHE if key in inherited else RUNTIME / "recovered") / key
        path = directory / "input.json"
        data = read(path)
        ordinal = split_key(key)[1]
        time = 3_000_000 + ordinal * 100_000
        if (data["t0_us"] != time or data["history"][-1]["official_frame"] != key or
                data["history"][-1]["raw_timestamp_micros"] != frame.frame.timestamp_micros or
                data["name"] != key):
            raise ValueError(f"Invalid input anchor {key}")
        if any(row["t_us"] > time for row in data["history"]):
            raise ValueError(f"Future frame in causal input {key}")
        position = list(zip(frame.past_states.pos_x, frame.past_states.pos_y, strict=True))
        if [p[:2] for p in data["ego"]["position"]] != [list(p) for p in position]:
            raise ValueError(f"Cached past pose differs from official state {key}")
        dynamic = [frame.past_states.vel_x[-1], frame.past_states.vel_y[-1],
                   frame.past_states.accel_x[-1], frame.past_states.accel_y[-1]]
        camera_offsets = [row["t_us"] - time for row in data["history"]]
        absent = sorted(set(FRONT) - set(camera_offsets))
        if (key in inherited and absent) or (key not in inherited and not absent):
            raise ValueError(f"Unexpected history coverage {key}")
        refs = valid_refs(frame)
        label = {"initial_speed": (dynamic[0] ** 2 + dynamic[1] ** 2) ** .5,
                 "category": categories[split_key(key)[0]]["scenario_cluster"],
                 "references": [list(zip(r.pos_x, r.pos_y, strict=True)) for r in refs],
                 "scores": [r.preference_score for r in refs]}
        evidence = {"input": bind(path), "dynamic": dynamic, "nominal_capture_offsets_us": camera_offsets,
                    "missing_nominal_offsets_us": absent, "official_target": {"shard": source[0].name,
                                                                              "byte_offset": source[1]}}
        return key, evidence, label

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(evaluate, sorted(rated)))
    observations = {key: evidence for key, evidence, _ in rows}
    labels = {key: label for key, _, label in rows}
    previous = read(CACHE / "labels.json")
    for key in inherited:
        old = previous[key]
        new = labels[key]
        if old["references"] != [[list(p) for p in row] for row in new["references"]]:
            raise ValueError(f"Changed cached reference {key}")
        if old["scores"] != new["scores"] or old["category"] != new["category"]:
            raise ValueError(f"Changed cached label metadata {key}")
    keys = sorted(rated)
    group_sizes = Counter(split_key(key)[0] for key in keys)
    availability = {"released_sequences": len(scenes), "rated_frames": len(keys), "rated_sequences": len(group_sizes),
                    "sequence_rating_counts": dict(Counter(map(str, group_sizes.values()))),
                    "unrated_sequences": sorted(scenes - set(group_sizes)),
                    "multi_rated_sequences": {scene: n for scene, n in group_sizes.items() if n > 1},
                    "by_category": dict(Counter(row["category"] for row in labels.values())),
                    "padded_targets": missing, "common_unpadded_targets": len(inherited)}
    once(RUNTIME / "manifest.json", {"observations": observations, "availability": availability,
                                     "categories": bind(category_path), "acquisition": bind(acquisition),
                                     "index_shards": [bind(index) for index in indexes]})
    once(RUNTIME / "labels.json", read_json_form(labels))
    print(availability, flush=True)


def read_json_form(value):
    # Receipt comparison uses the same nested list representation as JSON.
    import json
    return json.loads(json.dumps(value, allow_nan=False))


if __name__ == "__main__":
    prepare()
