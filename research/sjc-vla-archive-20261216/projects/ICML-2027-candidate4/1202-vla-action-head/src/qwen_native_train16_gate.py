"""Exercise two card rosters and actual Qwen native heads on four existing observations."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import qwen_native_train as native
import qwen_native_train16 as wrapper


SOURCE = Path("runtime/qwen_native_tiles_dsw_corpus")
GATE = Path("runtime/qwen_native_tiles_16lane_dsw")
RECORD = Path("records/qwen-native-train16-dsw.json")
ROWS = {"TRAIN": [3, 6], "TUNE": [0, 1]}


def route_gate():
    mask = [str(i) for i in range(15, -1, -1)]
    roster = wrapper.allocation(",".join(mask), 16)
    assert [r["seeds"] for r in roster.values()] == [[270781, 270782], [270783, 270784]]
    assert [list(r["trial_devices"].values()) for r in roster.values()] == [mask[:8], mask[8:]]
    assert roster["registered"]["argv"][3:] == ["src/qwen_native_train.py", "--recipe", str(wrapper.PRIMARY_RECIPE),
                                                   "--out", str(wrapper.PRIMARY_ROOT), "--devices", "8"]
    assert sum(len(r["trial_devices"]) for r in roster.values()) == 16
    ids = [f"GPU-{i}" for i in range(16)]
    assert wrapper.route(",".join(ids), 16) == {"registered": ids[:8], "supplementary": ids[8:]}
    for bad, count in [(None, 8), ("", 16), (",".join(["0"]*16), 16), (",".join(mask), 15)]:
        try:
            wrapper.route(bad, count)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid physical allocation passed routing")
    return roster


def export_gate_corpus():
    details = {}
    for split, rows in ROWS.items():
        source = SOURCE / split
        receipt = wrapper.read(source / "complete.json")
        dest = GATE / "corpus" / split
        dest.mkdir(parents=True)
        for name, digest in receipt["files"].items():
            assert wrapper.sha(source / name) == digest
            data = np.load(source / name, mmap_mode="r", allow_pickle=False)[rows]
            if name == "partners.npy":
                mapping = {old: new for new, old in enumerate(rows)}
                data = np.asarray([[mapping.get(int(x), -1) for x in row] for row in data], dtype=data.dtype)
                assert data[:, 0].tolist() == [1, 0]
            np.save(dest / name, data, allow_pickle=False)
        details[split] = np.load(dest / "token.npy", allow_pickle=False).tolist()
        wrapper.write_once(dest / "complete.json", {**receipt, "rows": len(rows), "source_engineering_rows": rows,
                             "files": {name: wrapper.sha(dest / name) for name in receipt["files"]}})
    return details


def run():
    roster = route_gate()
    tokens = export_gate_corpus()
    old = wrapper.read(Path("config/qwen-native-tiles-gate.json"))
    common = {**old["common"], "corpus": str(GATE / "corpus"), "pairs": 1}
    rank = next(t for t in old["trials"] if t["objective"] == "rank_levels")
    distill = next(t for t in old["trials"] if t["objective"] == "distill")
    extra = []
    for t, seed in [(rank, 270783), (distill, 270783), (rank, 270784)]:
        extra.append({**t, "name": t["name"][:-1] + str(seed-270780), "seed": seed})
    paths = {"registered": GATE / "registered.json", "supplementary": GATE / "supplementary.json"}
    wrapper.write_once(paths["registered"], {"common": common, "trials": [rank]})
    wrapper.write_once(paths["supplementary"], {"common": common, "trials": extra})
    preflight = native.validate_recipe
    details = {}
    for branch, trials in [("registered", [rank]), ("supplementary", extra)]:
        for trial in trials:
            name = trial["name"]
            args = SimpleNamespace(recipe=paths[branch], trial=name, device="cpu", out=GATE / branch / name)
            if branch == "registered":
                native.trial(args)
            else:
                with patch.object(wrapper, "validate_extra", preflight):
                    wrapper.extra_trial(args)
            proof = wrapper.read(args.out / "complete.json")
            pred = wrapper.read(args.out / "TUNE-plans.json")
            values = np.asarray(list(pred.values()))
            assert set(pred) == set(tokens["TUNE"]) and values.shape == (len(pred), 8, 3) and np.isfinite(values).all()
            assert proof["native_bridge_sha256"] == wrapper.ORIGINAL[Path(wrapper.TRAINER)]
            assert proof["predictions_sha256"] == wrapper.sha(args.out / "TUNE-plans.json")
            assert proof["scene_exposures"] == 4 and proof["recipe"] == common | trial
            details[name] = {"role": branch, "receipt_sha256": wrapper.sha(args.out / "complete.json"),
                             "exposure": [proof[k] for k in ("first_exposure_sha256", "full_exposure_sha256", "scene_exposures")],
                             "predictions_sha256": proof["predictions_sha256"], "steps": proof["recipe"]["steps"]}
    assert details["rank-levels-w192-s3"]["exposure"] == details["distill-w192-s3"]["exposure"]
    assert details["rank-levels-w192-s3"]["exposure"][1] != details["rank-levels-w192-s4"]["exposure"][1]
    wrapper.write_once(RECORD, {"status": "PASS_QWEN_NATIVE_TRAIN16_ENGINEERING", "spec": "two original TRAIN and two original TUNE scenes",
                      "training_device": "cpu", "device_routing": "simulated CUDA visibility", "routes": roster, "tokens": tokens,
                      "sources": wrapper.source_shas(), "trials": details})
    print(f"Four real TRAIN/TUNE observations, four heads with two updates each, and both 8-card rosters verified: {RECORD}")


if __name__ == "__main__":
    run()
