"""Find nuPlan trainval engineering cases with real, causal three-camera observations."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
import sys

from archive_audit import ROOT, drive, fingerprint, read_json, write_json
from nuplan_inputs import direction, ego_history, media_tree, TRAIN_MEDIA
from nuplan_media import CAMERAS, connection, exposures, index_records


sys.path.insert(0, str(ROOT / "src"))
from engine_select import read_windows, stable_key


DB_ROOT = Path("/mnt/data/nuplan-full/full_root/splits/trainval")
NAV_ROOTS = ["trainval_navsim_logs/trainval", "trainval_navsim_logs/test", "test_navsim_logs/test",
             "mini_navsim_logs/mini"]


def build(output, count, *, indexed_test=False):
    excluded = {drive(path.stem) for folder in NAV_ROOTS
                for path in (Path("/mnt/data/navsim") / folder).glob("*.pkl")}
    reserved = set()
    for path in (ROOT / "inputs").glob("engine-test*.json"):
        reserved.update(row["recording"] for row in read_json(path)["scenarios"])
    if indexed_test:
        indexed = index_records()
        root = DB_ROOT.with_name("test")
        stems = {key.split("/")[0] for key in indexed}
        candidates = {root / f"{stem}.db" for stem in stems if (root / f"{stem}.db").is_file()
                      and drive(stem) not in reserved
                      and all(f"{stem}/{camera}" in indexed for camera in CAMERAS)}
    else:
        candidates = {
            DB_ROOT / f"{log.name}.db" for folder in TRAIN_MEDIA.glob("nuplan-v1.1_train_camera_*")
            for log in folder.iterdir() if (DB_ROOT / f"{log.name}.db").is_file()
            and drive(log.name) not in (excluded | reserved)
        }
    used, rows, reasons = set(), [], Counter()
    for db in sorted(candidates, key=lambda path: stable_key(path.name)):
        if drive(db.stem) in used:
            continue
        try:
            for case in read_windows(db, None):
                try:
                    if indexed_test:
                        exposures(db, case["token"], case["timestamp_us"])
                    else:
                        media_tree(case)
                    with closing(connection(db)) as conn:
                        ego = ego_history(conn, case["token"], case["timestamp_us"])
                    route = direction(case, ego["absolute_rear_axle"])
                    if not route["available"]:
                        reasons["route_less_than_30m"] += 1
                        continue
                except (ValueError, OSError, KeyError) as exc:
                    reasons[str(exc).split(":", 1)[0].split(" for ", 1)[0]] += 1
                    continue
                rows.append(case)
                used.add(case["recording"])
                print(f"smoke input {len(rows)} {case['token']} {case['recording']} {route['command']}", flush=True)
                break
        except (ValueError, OSError, KeyError) as exc:
            reasons[type(exc).__name__] += 1
        if len(rows) == count:
            break
    if len(rows) < count:
        raise RuntimeError(f"Only {len(rows)} camera-confirmed smoke observations in {len(candidates)} logs: {reasons}")
    write_json(output, {"split": "test" if indexed_test else "trainval", "role": "engineering_smoke", "scenarios": rows,
                        "candidate_logs": len(candidates),
                        "excluded_prefixes": sorted(reserved if indexed_test else excluded | reserved),
                        "scene_novelty": "known recording, fresh posterior" if indexed_test else "outside NAVSIM",
                        "rejected": reasons, "selector": fingerprint(Path(__file__))})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--count", type=int, default=4)
    cli.add_argument("--indexed-test", action="store_true")
    args = cli.parse_args()
    build(args.output, args.count, indexed_test=args.indexed_test)
