"""Check the exact join between anonymous native menus and the learning board."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def array_digest(values):
    return sha256(np.asarray(values, dtype="<f8").tobytes(order="C")).hexdigest()


def verify(crosswalk, methods, board):
    source = crosswalk["sha256"]
    require(crosswalk["schema_version"] == 1 and digest(board) == source["learning_board"],
            "Different learning board")
    method_files = source["methods_files"]
    require(set(method_files) == {"records.json", "verify_methods.py", "manifest.json"},
            "Crosswalk has incomplete source bindings")
    for name, fingerprint in method_files.items():
        require(digest(methods / name) == fingerprint,
                f"Different methods file: {name}")
    native = json.loads((methods / "records.json").read_bytes())
    require(all(crosswalk[k] == native[k] for k in ("slot_names", "world_names")),
            "World or action slot order changed")
    tools = runpy.run_path(str(methods / "verify_methods.py"))
    rows = {r["anchor"]: r for r in native["rows"]}
    links = crosswalk["links"]
    require(len(rows) == len(native["rows"]) == 122 and set(rows) == set(links),
            "Crosswalk does not cover the native anchor roster exactly once")

    output = {}
    with np.load(board, allow_pickle=False) as archive:
        for split, fresh, full, expected_groups, expected_full_groups in (
                ("train", 55, 90, 12, 13), ("test", 67, 67, 33, 33)):
            fields = ("paths", "disp", "truth", "eligible", "aliases", "canonical", "recordings")
            arrays = {f: archive[f"{split}_{f}"] for f in fields}
            shapes = ((full, 10, 17, 3), (full, 6, 17), (full, 6, 10),
                      (full, 10), (full, 10), (full, 10), (full,))
            require(all(arrays[f].shape == shape for f, shape in zip(fields, shapes, strict=True)),
                    f"Wrong learning dimensions in {split}")
            visited, forward, backward = set(), {}, {}
            for key, row in rows.items():
                if row["split"] != split:
                    continue
                link = links[key]
                i = link["row"]
                require(link["split"] == split and type(i) is int and 0 <= i < full and i not in visited,
                        f"Invalid or duplicate board row for {key}")
                visited.add(i)
                native_labels = np.asarray(tools["compare_grid"](row)).reshape(6, 10)
                require(np.array_equal(native_labels, arrays["truth"][i]), f"Native terminal outcome differs for {key}")
                require(np.array_equal(row["aliases"], arrays["aliases"][i]) and
                        np.array_equal(row["route_eligible"], arrays["eligible"][i]) and
                        np.array_equal(np.arange(10) == arrays["aliases"][i], arrays["canonical"][i]),
                        f"Slot aliases or route eligibility differ for {key}")
                motion = arrays["disp"][i]
                require(array_digest(arrays["paths"][i]) == link["ordered_paths_sha256"] and
                        array_digest(motion) == link["ordered_scripts_sha256"] and
                        np.array_equal(motion, tools["programs"](row["initial_actor_speed_m_s"])),
                        f"Ordered numeric paths or motion scripts differ for {key}")
                group, code = row["recording"], int(arrays["recordings"][i])
                require(forward.setdefault(group, code) == code and backward.setdefault(code, group) == group,
                        f"Recording partition differs for {key}")
            require(len(visited) == fresh and len(forward) == expected_groups and
                    np.unique(arrays["recordings"]).size == expected_full_groups, f"Incomplete {split} population")
            unlinked = sorted(set(range(full)) - visited)
            if split == "train":
                require(unlinked == crosswalk["historical_train_rows"] and len(unlinked) == 35,
                        "Historical training complement differs")
            else:
                require(not unlinked, "Some test rows are not linked")
            output[split] = {"native_menus": fresh, "native_cells": 60 * fresh,
                             "linked_recordings": len(forward), "learning_board_rows": full,
                             "learning_board_recordings": expected_full_groups, "unlinked_rows": len(unlinked)}

    return {"status": "accepted", "menus_verified": sum(v["native_menus"] for v in output.values()),
            "native_cells_verified": sum(v["native_cells"] for v in output.values()),
            "historical_training_rows_outside_native_package": output["train"]["unlinked_rows"],
            "historical_training_cells_outside_native_package": 60 * output["train"]["unlinked_rows"],
            "splits": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", type=Path, default=HERE / "../fresh-menus/package")
    parser.add_argument("--board", type=Path, default=HERE / "../learning/anonymous-reproduction/board.npz")
    args = parser.parse_args()
    crosswalk = json.loads((HERE / "crosswalk.json").read_bytes())
    print(json.dumps(verify(crosswalk, args.methods, args.board), indent=2, sort_keys=True))
