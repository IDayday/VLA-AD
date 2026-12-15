"""Validate the released AutoVLA-D JSONL and join it to the frozen NAVSIM splits."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parents[1]
B4 = PROJECT / "1127-batch4-edge-navsim-posttraining"
SOURCE = STAGE / "data/cot.jsonl"
FOLDER_ID = "1T5kgpoeLcoKxoguCWJprfR3JP3WVrEt6"
FILE_ID = "1UFC8nKtzmuc9sGsSca_9fYBRbEuWiwOj"
EXPECTED_SHA256 = "c798be78fdb28634d35005a680dc56c5eb854031a325bf6b5ffcfa062cef7188"
EXPECTED_SIZE = 107832040
TOKEN = re.compile(r"[0-9a-f]{16}")
THINKING = re.compile(r"</?thinking\s*>", re.IGNORECASE)
OBJECTS = {
    "animal", "conflicting_pedestrian", "conflicting_vehicle", "construction", "cyclist",
    "door_opening_vehicle", "emergency_vehicle", "nearby_vehicle", "road_hazard",
    "special_vehicle", "traffic_element", "weather_condition",
}


def load_rows(folder, name):
    rows = json.loads((folder / f"{name}.json").read_text())
    indexed = {row[0]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicated NAVSIM token in {name}")
    return indexed


def write(path, obj, *, compact=False):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                             indent=None if compact else 2) + "\n")
    tmp.replace(path)


def main():
    with SOURCE.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if SOURCE.stat().st_size != EXPECTED_SIZE or source_hash != EXPECTED_SHA256:
        raise ValueError("The download does not match the released Drive file")
    table = {}
    tags_removed = 0
    with SOURCE.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            row = json.loads(line)
            token = row["id"]
            if not TOKEN.fullmatch(token) or token in table:
                raise ValueError(f"Missing or duplicated track token on line {line_no}: {token}")
            label = json.loads(row["predict"])
            objects = label["critical_objects"]
            if objects.keys() != OBJECTS or any(value not in ("yes", "no") for value in objects.values()):
                raise ValueError(f"Unexpected critical-object labels at {token}")
            meta = label["meta_behaviour"]
            if meta.keys() != {"speed", "command"} or any(not isinstance(value, str) or not value for value in meta.values()):
                raise ValueError(f"Unexpected behavior labels at {token}")
            source_text = label["explanation"]
            cot, tags = THINKING.subn("", source_text)
            tags_removed += bool(tags)
            cot = " ".join(cot.split())
            if not cot or "<|" in cot or "|>" in cot:
                raise ValueError(f"Empty explanation or tokenizer control text at {token}")
            table[token] = (cot, meta)

    train = load_rows(B4 / "work/index", "TRAIN")
    tune = load_rows(B4 / "selection/index", "TUNE")
    test = load_rows(B4 / "selection/index", "TEST")
    if train.keys() & tune.keys() or train.keys() & test.keys() or tune.keys() & test.keys():
        raise ValueError("The project split manifests overlap")
    missing = train.keys() - table.keys()
    test_overlap = test.keys() & table.keys()
    if missing or test_overlap:
        raise ValueError(f"Expected full TRAIN coverage and zero NAVTEST overlap, got {len(missing)=}, {len(test_overlap)=}")

    train_cot = {token: table[token][0] for token in train}
    by_command = defaultdict(list)
    for token in tune:
        if token in table:
            text, meta = table[token]
            by_command[meta["command"]].append([tune[token], text, meta])
    holdout = [item for group in sorted(by_command) for item in by_command[group][:5]]
    if not holdout:
        raise ValueError("No CoC holdout can be constructed from TUNE")
    write(STAGE / "data/train-coc.json", train_cot, compact=True)
    write(STAGE / "data/tune-coc-holdout.json", holdout)
    report = dict(status="PASS", source_id=FILE_ID, folder_id=FOLDER_ID, source_bytes=EXPECTED_SIZE,
                  source_sha256=source_hash, label_rows=len(table), train_rows=len(train),
                  train_label_rows=len(train_cot), tune_label_rows=len(tune.keys() & table.keys()),
                  navtest_label_rows=len(test_overlap), outside_project_splits=len(table.keys() - (train.keys() | tune.keys() | test.keys())),
                  normalized_thinking_wrappers=tags_removed, holdout_rows=len(holdout),
                  holdout_maneuvers=dict(Counter(row[2]["command"] for row in holdout)),
                  explanation_words_max=max(len(text.split()) for text in train_cot.values()))
    write(STAGE / "records/annotations-accepted.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
