"""Derived measurements from 052f87b only. No training data required."""
import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "noisemap19-exploration-results"


def table(name):
    with (DATA / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def audit():
    stats = json.loads((DATA / "variance.json").read_text())
    frac = stats["within"] / stats["single"]
    assert abs(.75 * frac - stats["reduction"]) < 1e-10
    bc = dict(single=stats["single"], conditional=stats["within"],
              relative_4=.75 * frac, ceiling=frac,
              ceiling_ci=[v / .75 for v in stats["interval"]],
              limit_trace=stats["single"] - stats["within"],
              break_even_time_factor=1 / (1 - .75 * frac))

    gram = {(a["arm"], a["layer"], a["component"]): a for a in table("gram")}
    projections = {}
    parts = ["offset", "within_target", "within_other", "SL", "between_fail", "between_other"]
    for group in table("grouping"):
        arm, layer = group["mode"], group["layer"]
        def dot(i, j):
            return float(gram[arm, layer, i][j])
        denom = dot("policy", "policy")
        share = {k: dot(k, "policy") / denom for k in parts}
        assert abs(sum(share.values()) - 1) < 1e-5
        projections[arm + "_" + layer] = dict(
            cohit=int(group["both"]), groups=int(group["groups"]),
            norm_SL=float(gram[arm, layer, "SL"]["norm"]),
            signed_projection=share, squared_SL=dot("SL", "SL") / denom)

    th = {(v["fold"], v["metric"]): v for v in table("threshold")}
    discovery, gaps = [], []
    for split in ("hold", "hold_2"):
        s = {row["metric"]: row for row in table(split + "_metrics") if row["weight"] == "log"}
        def count(key):
            return float(s[key]["sum"])
        assert int(s["AB_valid_time"]["n"]) == 256
        d = {}
        for tag in ["B", "C"]:
            # AB_novel_time is relative to A16; B_novel has a different prefix and rule.
            novel = int(count("A" + tag + "_novel_time"))
            lift = int(count("A" + tag + "_win_time"))
            strict = int(th[split, tag]["sum"])
            assert strict <= lift <= novel
            d[tag] = dict(novel=novel, gain=lift, strict=strict,
                          nonempty=int(count("A" + tag + "_valid_time")))
        discovery.append(d)
        # 'sum' is the frame total. Missing upgrade opportunity is assigned zero
        # only for this opportunity accounting. No missing PDMS is imputed.
        gaps.append({k: count("AB_" + k + "_time") / 256
                     for k in ("missed", "execution", "selection")})
        if split == "hold":
            clip = {}
            for q in ("F", "PDMS", "dual", "span3"):
                high = (count("wide_clip1_" + q) - count("A_" + q)) / 256
                low = (count("deploy_" + q) - count("low_clip5_" + q)) / 256
                clip[q] = dict(at_04=high, at_0001=low, interaction=high - low)
    pooled = {k: (gaps[0][k] + gaps[1][k]) / 2 for k in gaps[0]}
    ex, miss = pooled["execution"], pooled["missed"]
    shared = th["hold_paired", "log"]
    strict_lift = float(shared["mean"])
    assert abs(strict_lift - sum(d["C"]["strict"]-d["B"]["strict"] for d in discovery) / 512) < 1e-10
    def teacher(arm):
        return float(th["hold", arm + "_fallback"]["mean"])
    return dict(source="052f87b", bc=bc, projections=projections, clips=clip,
                discovery=discovery, strict_lift=strict_lift,
                strict_ci=json.loads(shared["lohi"]), frame_gaps=gaps, frame_mean=pooled,
                within_fraction=ex / (ex + miss), within_ratio=ex / miss,
                teacher_delta=teacher("union") - teacher("within"))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
