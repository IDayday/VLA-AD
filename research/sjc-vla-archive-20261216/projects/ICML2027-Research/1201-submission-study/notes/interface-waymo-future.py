"""Read only the selected 477 indexed records and export their logged ego futures."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from interface_waymo_split import ADAPTATION, MANIFEST, OUT, read

sys.path.insert(0, str(ADAPTATION))
from prepare import read_at


RAW = Path("/mnt/data/waymo_open_dataset_end_to_end_camera_v_1_0_0")


def extract(shard_and_records):
    shard, records = shard_and_records
    trajectories = {}
    for frame, offset in sorted(records, key=lambda row: row[1]):
        packet = read_at((shard, offset, None), frame)
        state = packet.future_states
        trajectories[frame] = list(zip(state.pos_x, state.pos_y, strict=True))
    return trajectories


if __name__ == "__main__":
    frames = {row["frame"] for row in read(MANIFEST)}
    addresses = []
    for index in sorted((ADAPTATION / "work/frame-index").glob("*.json")):
        matches = [(key, offset) for key, offset, _ in read(index)["entries"] if key in frames]
        if matches:
            addresses.append((RAW / index.stem, matches))
    futures = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(extract, addresses):
            futures.update(result)
    assert set(futures) == frames
    (OUT / "logged-futures.json").write_text(json.dumps(futures, allow_nan=False))
    print("Indexed futures", len(futures), "with lengths", sorted({len(x) for x in futures.values()}))
