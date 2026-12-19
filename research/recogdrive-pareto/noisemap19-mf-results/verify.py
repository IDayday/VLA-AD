"""No private data or third-party imports needed for the public audit."""
import json, hashlib, math
from pathlib import Path

d = Path(__file__).resolve().parent


def read(n):
    return json.loads((d / (n + ".json")).read_text())


summary = read("deployment")
for line in (d / "files.sha256").read_text().splitlines():
    h, f = line.split("  ")
    assert hashlib.sha256((d / f).read_bytes()).hexdigest() == h
n = zero = 0
for f, total in [("train", 570), ("cal", 167), ("eval", 263)]:
    fold = summary["folds"][f]
    assert fold["n"] == total
    for a in fold["seeds"].values():
        assert (
            a["slots"] == 128 * total and a["max_parity"] == 0 and a["max_solo"] < 0.001
        )
        n += a["slots"]
        zero += a["zero"]
    if f == "train":
        continue
    s, r = read(f + "-search"), read(f + "-router")
    assert s["scenes"] == r["test_n"] == total and s["logs"] == fold["logs"]
    assert r["train_n"] == 570 and r["steps"] == 1600 and r["batch"] == 16
    assert s["seeds"] == [239, 91, 137]
    assert set(r["runs"]) == {"19", "37", "71"}
    assert sum(a["frames"] for a in s["reference"].values()) == total
    for a in s["arms"].values():
        k = a["frame_counts"]["repeat_strict_any"]
        assert (
            k == 1
            and k <= min(a["frame_counts"]["strict_02"])
            and k <= fold["upper_same_new_class"]
        )
    for arm, data in fold["router"].items():
        scores = []
        for run in r["runs"].values():
            curve = run[arm]["curve"]
            assert curve[0]["updates"] == 0 and curve[-1]["slots"] == 409600
            assert all(v["updates"] * 16 * 16 == v["slots"] for v in curve)
            scores.append(curve[-1]["expected_and_top1_reward"][0])
            area = (
                sum(
                    (b["updates"] - a["updates"])
                    * (
                        a["expected_and_top1_reward"][0]
                        + b["expected_and_top1_reward"][0]
                    )
                    / 2
                    for a, b in zip(curve, curve[1:])
                )
                / 1600
            )
            assert math.isclose(area, run[arm]["normalized_auc"][0], abs_tol=1e-10)
        assert math.isclose(sum(scores) / 3, data["end"]["expected_and_top1_reward"][0])
assert (n, zero) == (238080, 83993)
assert read("cal-archive-search")["source"] == "archive"
assert read("paired-retry-oof")["n"] == 718
print(
    "Verified",
    n,
    "fresh slots,",
    zero,
    "zero scores, 3 seeds and 4 router estimators on both folds.",
)
