"""Visible four-frame requests and independent online chains for the formal panels."""

from pathlib import Path

import numpy as np

from credit_inertia import DATA, TASK, identity, observation, raw_log, read, shift
from credit_inertia_freeze import CONFIRM, HARD, RULE, SELECTED, protocol


SCOPES = ("TUNE-confirmation", "TEST", "NAVHARD")
HARD_ROWS = TASK / "cache/vlm-manifests/NAVHARD.json"
TEST_ROWS = TASK / "cache/vlm-manifests/TEST.json"


def locked():
    rule = read(RULE)
    selection = read(SELECTED)
    if rule != protocol() or selection["status"] != "PASS" or selection["rule_sha256"] != identity(RULE):
        raise ValueError("Formal scores require the original registered weight choice")
    if set(selection["policies"]) != set(rule["methods"]) or any(
        value["beta"] not in rule["beta_grid"] for value in selection["policies"].values()
    ):
        raise ValueError("Frozen development choice has the wrong arms or weights")
    return rule, selection


def hard_rows():
    data = read(HARD)
    official = {row["token"]: row for row in data["cases"]}
    if len(official) != 5912 or len(data["mapping"]) != 225:
        raise ValueError("Changed official NavHard membership")
    rows = {}
    for group, (later, earlier, branches) in enumerate(data["mapping"]):
        for branch, pair in enumerate([(later, earlier), *map(tuple, branches)]):
            now, old = [official[token] for token in pair]
            source = now.get("source_metadata", now.get("raw_path"))
            if (not source or source != old.get("source_metadata", old.get("raw_path")) or
                    now["synthetic"] != bool(branch) or old["synthetic"] != bool(branch) or
                    now["history_frame_tokens"][:3] != old["history_frame_tokens"][-3:] or
                    now["history_frame_tokens"][-2] != old["token"] or now["log_name"] != old["log_name"]):
                raise ValueError("NavHard branch does not supply a causal preceding observation")
            chain = f"group-{group:03d}/branch-{branch:03d}"
            for step, entry in enumerate((old, now)):
                image = Path(entry["images"][0])
                token = entry["token"]
                if token in rows or entry["history_frame_tokens"][-1] != token:
                    raise ValueError("A request does not uniquely belong to its verified branch")
                rows[token] = {**entry, "session": chain, "chain": chain, "step": step, "raw_path": source,
                               "sensor_root": str(image.parents[2]), "expected_current_image": str(image),
                               "allowed_memory_predecessor": old["token"] if step else None}
    if set(rows) != set(official):
        raise ValueError("NavHard branches must cover each official query exactly once")
    return rows


def population(scope):
    rule = read(RULE)
    sources = {"TUNE-confirmation": CONFIRM, "TEST": TEST_ROWS, "NAVHARD": HARD}
    if scope not in sources or rule["panels"][scope]["manifest_sha256"] != identity(sources[scope]):
        raise ValueError("Formal scorer and visibility contract disagree on the population")
    if scope == "NAVHARD":
        sealed = read(HARD_ROWS)
        if sealed["source_sha256"] != identity(HARD):
            raise ValueError("The raw NavHard request manifest changed")
        order = [row["token"] for row in sealed["rows"]]
        rows = hard_rows()
    else:
        data = read(DATA)
        split = scope.split("-")[0]
        raw = (data["rows"][index] for index in data["indices"][split])
        rows = {row["token"]: {**row, "chain": row["log_name"], "step": row["frame_index"]} for row in raw}
        if scope == "TUNE-confirmation":
            order = read(CONFIRM)["tokens"]
        else:
            order = [row["token"] for row in read(TEST_ROWS)["rows"]]
    if (len(order) != rule["panels"][scope]["size"] or len(set(order)) != len(order) or
            not set(order).issubset(rows)):
        raise ValueError("The formal K64 menu and official target must share exact tokens")
    return [rows[token] for token in order]


def frame_window(row):
    log = raw_log(row["raw_path"])
    index = row.get("frame_index")
    if index is None:
        places = [i for i, tick in enumerate(log) if tick["token"] == row["token"]]
        if len(places) != 1:
            raise ValueError("Cannot resolve the actual NavHard request in its branch")
        index, = places
    seen = log[index - 3:index + 1]
    permitted_names = {row["log_name"]}
    if row.get("synthetic"):
        permitted_names.add(Path(row["raw_path"]).stem)
    log_names = {tick["log_name"] for tick in seen}
    if len(seen) != 4 or seen[-1]["token"] != row["token"] or len(log_names) != 1 or not log_names <= permitted_names:
        raise ValueError(f"Invalid observation history at {row['token']}")
    if "history_frame_tokens" in row:
        if [tick["token"] for tick in seen] != row["history_frame_tokens"]:
            raise ValueError("The source log does not supply the same four advertised NavHard frames")
        for actual, approved in zip(seen, row["raw_states"], strict=True):
            for key, value in approved.items():
                np.testing.assert_array_equal(actual[key], value, err_msg=f"Unexpected NavHard request state {row['token']}")
        current = Path(row["sensor_root"]) / seen[-1]["cams"]["CAM_F0"]["data_path"]
        if current != Path(row["expected_current_image"]):
            raise ValueError("NavHard image path escaped the request's source branch")
    return index, seen


def vehicle_schedule(row, frames):
    ticks = [observation(frame, row["session"]) for frame in frames]
    valid = bool(shift(ticks[-2], ticks[-1]) and shift(ticks[-3], ticks[-2]) and shift(ticks[-4], ticks[-3]))
    return ticks, valid


def previous_sensor(row, frames, index):
    from spatial_vlm import observed_camera

    cams = frames[-2].get("cams", {})
    front = cams.get("CAM_F0")
    if not front or not front.get("data_path") or not (Path(row["sensor_root"]) / front["data_path"]).is_file():
        return None
    return observed_camera({**row, "token": frames[-2]["token"], "frame_index": index - 1})
