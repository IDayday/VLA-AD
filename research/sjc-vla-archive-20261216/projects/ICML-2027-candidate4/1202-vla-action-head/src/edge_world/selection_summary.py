"""Score the corrected official single-frame choices using each case's full native menu."""
import json
from pathlib import Path
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "src/edge_teacher"))
from features import read_metadata
from transfer import sha


def main():
    base = TASK / "runtime/edge-world-teacher"
    canonical = base / "author-selection/priority-fit"
    proof = json.loads((canonical / "complete.json").read_bytes())
    assert proof["selected_sha256"] == sha(canonical / "selected.npz") and proof["weights"][1][-1] == 2.1
    with np.load(canonical / "selected.npz") as z:
        lookup = {t: a for t, a in zip(z["tokens"].astype(str), z["selected"], strict=True)}
    result = {}
    for col, version in enumerate(("v1", "v2")):
        folder = base / "native/fit-world-menu" / version
        info = json.loads((folder / "complete.json").read_bytes())
        assert sha(folder / "metrics.npy") == info["files_sha256"]["metrics.npy"]
        tokens = np.load(folder / "tokens.npy").astype(str)
        assert set(tokens) == set(lookup)
        names = np.load(folder / "candidate_ids.npy")[0].tolist()
        offset = names.index("world-slot-00")
        vals = np.load(folder / "metrics.npy", mmap_mode="r")[:, :, info["metric_names"].index("score" if version == "v1" else "score_no_ec")]
        ids = np.array([lookup[t][col] for t in tokens])
        choices = vals[np.arange(len(tokens)), offset + ids] * 100
        sessions = read_metadata("TRAIN", tokens, ["session"])["session"]
        groups, ix, counts = np.unique(sessions, return_inverse=True, return_counts=True)
        draws = np.random.default_rng(271004).integers(0, len(groups), (10000, len(groups)))
        comparisons = {}
        for label in ("demo", "drivor-v1", "world-" + version):
            d = choices - 100 * vals[:, names.index(label)]
            total = np.bincount(ix, weights=d, minlength=len(groups))
            ci = np.quantile(total[draws].sum(1) / counts[draws].sum(1), [.025, .975])
            comparisons[label] = {"points": float(d.mean()), "ci95": ci.tolist(), "gate": bool(d.mean() >= .3 and ci[0] > 0)}
        result[version] = {"native_pp": float(choices.mean()), "paired": comparisons,
                           "qualifies": any(comparisons[l]["gate"] for l in ("demo", "drivor-v1")),
                           "native_receipt_sha256": sha(folder / "complete.json")}
    record = {"status": "OFFICIAL_SINGLE_FRAME_CORRECTED_NATIVE_SOURCE", "recordings": len(groups), "rows": len(tokens),
              "selection_sha256": sha(canonical / "complete.json"), "protocols": result}
    (canonical / "native-summary.json").write_text(json.dumps(record, indent=2) + "\n")
    print({v: (r["native_pp"], r["qualifies"]) for v, r in result.items()})


if __name__ == "__main__":
    main()
