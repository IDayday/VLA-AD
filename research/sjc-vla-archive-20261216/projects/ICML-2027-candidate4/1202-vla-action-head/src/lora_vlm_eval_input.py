"""Fixed observed cases for original-image NAVSIM inference."""
from features_data import NAVHARD_INDEX, NAVSIM_INDEX, read_json
from features_navhard import NavHardCases, SCORING_INDEX


COUNTS = {"TUNE": 17475, "TEST": 12146, "NAVHARD": 5912}


def references(split):
    return [NAVHARD_INDEX, SCORING_INDEX] if split == "NAVHARD" else [NAVSIM_INDEX]


def observations(split):
    if split == "NAVHARD":
        rows = NavHardCases().selected_cases()
    else:
        identity = read_json(NAVSIM_INDEX)
        fields = ("token", "raw_path", "frame_index", "sensor_root", "log_name", "session")
        rows = []
        for index in identity["indices"][split]:
            row = identity["rows"][index]
            if row["global_index"] != index or row["population"] != split:
                raise ValueError("Global split identity changed")
            rows.append({"index": index, **{key: row[key] for key in fields}})
        rows.sort(key=lambda row: (row["raw_path"], row["frame_index"]))
    if len(rows) != COUNTS[split] or len({row["token"] for row in rows}) != len(rows):
        raise ValueError(f"Incomplete observed {split} population")
    return rows


def smoke_tune():
    rows = observations("TUNE")
    selected = [rows[1 + len(rows) * i // 4] for i in range(4)]
    if len({row["raw_path"] for row in selected}) != len(selected):
        raise ValueError("Expected four fixed TUNE observations from different logs")
    return selected
