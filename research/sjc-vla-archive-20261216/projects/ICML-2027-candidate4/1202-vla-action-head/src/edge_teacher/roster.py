"""Make causal-feature priority panels and disjoint recordings for teacher-transfer research."""
import hashlib
import json
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[2]
OUT = TASK / "runtime/edge-priority-panel"
SOURCE = TASK / "runtime/public_planner_teacher/author-project-token-crosswalk.npz"


def key(value):
    return hashlib.sha256(("edge-teacher-270991/" + str(value)).encode()).digest()


def sample(tokens, sessions, size):
    groups, counts = np.unique(sessions, return_counts=True)
    fitting = (size - len(groups)) * (counts - 1) / (len(tokens) - len(groups))
    quotas = np.floor(fitting).astype(int) + 1
    order = sorted(range(len(groups)), key=lambda i: (-(fitting[i] % 1), key(groups[i])))
    quotas[order[:size - quotas.sum()]] += 1
    result = []
    for group, quota in zip(groups, quotas, strict=True):
        group_tokens = sorted(tokens[sessions == group].tolist(), key=key)
        result.extend(group_tokens[:quota])
    if len(set(result)) != size:
        raise ValueError("Inconsistent stratified sampling")
    return sorted(result, key=lambda t: key("order/" + t))


def save(name, value):
    path = OUT / name
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Existing selection changed: {path}")
    if not path.exists():
        path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(SOURCE, allow_pickle=False) as z:
        token, session, author, project = (z[k].astype(str) for k in ("token", "session", "author_split", "project_split"))
    train = project == "TRAIN"
    fit = train & (author == "train")
    withheld = train & (author == "val")
    groups, counts = np.unique(session[withheld], return_counts=True)
    if fit.sum() != 72075 or withheld.sum() != 13738 or len(groups) != 45:
        raise ValueError("Author/project source split changed")
    sides, sizes = [[], []], [0, 0]
    for i in sorted(range(len(groups)), key=lambda i: (-counts[i], key(groups[i]))):
        side = int(sizes[1] < sizes[0])
        sides[side].append(groups[i])
        sizes[side] += int(counts[i])
    masks = {"fit": fit, "design": withheld & np.isin(session, sides[0]),
             "confirm": withheld & np.isin(session, sides[1]), "development": project == "TUNE"}
    quotas = {"fit": 5120, "design": 1536, "confirm": 1536, "development": 2048}
    rosters = {k: sample(token[m], session[m], quotas[k]) for k, m in masks.items()}
    train_priority = sorted(rosters["fit"] + rosters["design"] + rosters["confirm"], key=lambda t: key("order/" + t))
    hashes = {"TRAIN": save("TRAIN.json", train_priority), "TUNE": save("TUNE.json", rosters["development"])}
    for name in masks:
        hashes[name] = save(name + ".json", rosters[name])
    sets = {name: np.unique(session[mask]).tolist() for name, mask in masks.items()}
    if sum(map(len, sets.values())) != len(set(sum(sets.values(), []))):
        raise ValueError("Recording overlap between panels")
    result = {"status": "BOUND_BY_RECORDING_BEFORE_EDGE_HEAD_LABELS", "sizes": quotas,
              "total_per_source_group": {k: int(v.sum()) for k, v in masks.items()},
              "recordings": sets, "sha256": hashes, "author_source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "teacher_authors_used_validation": True, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save("complete.json", result)
    print(OUT, quotas, {k: len(v) for k, v in sets.items()})


if __name__ == "__main__":
    main()
