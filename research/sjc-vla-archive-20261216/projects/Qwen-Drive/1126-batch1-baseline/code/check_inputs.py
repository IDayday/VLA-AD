"""Check real NAVSIM reconstruction against four-frame, annotation-free copies."""

import argparse
import pickle
from pathlib import Path

import numpy as np

from batch_contract import read, write
from nav_input import load_scene, observations

ALLOWED = ("token", "timestamp", "scene_token", "ego2global_translation", "ego2global_rotation",
           "ego_dynamic_state", "driving_command", "cams")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path, nargs="+")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = []
    found = set()
    for path in args.queries:
        for query, case in read(path).items():
            split = "+".join(case["splits"])
            history, published, _, _, regular = observations(case)
            key = (split, bool(case.get("synthetic")), regular)
            if key in found:
                continue
            found.add(key)
            minimal = [{name: frame[name] for name in ALLOWED} for frame in history]
            minimal.append({"token": "irrelevant_future_frame", "timestamp": int(published[-1]) + 500_000})
            control = args.output / f"{query}-public-only.pkl"
            control.parent.mkdir(parents=True, exist_ok=True)
            control.write_bytes(pickle.dumps(minimal, protocol=pickle.HIGHEST_PROTOCOL))
            original, index = load_scene(case)
            replacement, copy_index = load_scene({**case, "raw_path": str(control), "frame_index": 3})
            attributes = ("history", "history_velocity", "history_acceleration", "ego_status",
                          "driving_command", "nav_command")
            if (not all(np.array_equal(getattr(original, prop), getattr(replacement, prop))
                        for prop in attributes) or not np.array_equal(original.history[-1], np.zeros(3))
                    or original.instruction() != replacement.instruction()
                    or index["camera_paths"] != copy_index["camera_paths"]
                    or max(index["camera_timestamps_us"]) != published[-1]):
                raise ValueError(f"NAVSIM cue leakage or invalid ego frame at {query}")
            control.unlink()
            evidence.append({"token": case["token"], "split": split, "synthetic": bool(case.get("synthetic")),
                             "gap": not regular, "unchanged": list(attributes),
                             "published_us": published.tolist(), "selected_us": index["camera_timestamps_us"],
                             "instruction_exact": True})
    write(args.output / "causality.json", evidence)
    print(f"Verified {len(evidence)} real public-input cases")


if __name__ == "__main__":
    main()
