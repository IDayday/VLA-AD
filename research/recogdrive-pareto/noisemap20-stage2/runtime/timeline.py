"""Export fixed epoch-paired controls only. No validation best-of-series selection."""

import argparse
import json
from pathlib import Path


def get(d, name):
    return json.loads((d / (name + ".json")).read_bytes())


def extract(src, e):
    d = src / str(e)
    proof = get(d, "verified")
    data = get(d, "summary")
    use = [
        "PDMS",
        "progress",
        "F",
        "NC",
        "TTC",
        "DAC",
        "F_and_PDMS_below80",
        "F_and_PDMS_atleast80",
        "both_correct",
        "stable_pair",
        "route_slow",
        "0-64-classes",
        "0-64-F",
    ]
    report = {}
    for k, v in data.items():
        rows = {
            a: {name: v[a][name] for name in use}
            for a in ("full", "high", "high_minus_full")
        }
        i = 0 if k == "natural" else 1
        for a in ("full", "high"):
            t = get(d, a + "-report")["2-" + str(i)]
            reference = dict(
                t["solo"],
                **{
                    m: t["control"]["paired"][m]
                    for m in ("stable_pair", "both_correct")
                },
            )
            for m, x in reference.items():
                assert abs(x - rows[a][m]["estimate"]) < 1e-7
        report[k] = dict(
            frames=v["sample"]["frames"],
            logs=v["sample"]["logs"],
            transition=v["transitions"],
            **rows,
        )
    return dict(epoch=e, proof=proof, panels=report)


def verify(data):
    assert [r["epoch"] for r in data] == list(range(100, data[-1]["epoch"] + 1, 10))
    for row in data:
        e = row["epoch"]
        for v in row["proof"].values():
            assert v["epoch"] == e and v["step"] == 665 * e and v["tensors"] == 562
            assert len(v["state"]) == len(v["archive"]) == 64
            if not v["frozen"]:
                assert v["evaluation"] == "retained" and not v["transient_compared"]
        for key, v in row["panels"].items():
            assert (
                v["frames"]
                == sum(map(sum, v["transition"]))
                == (256 if key == "natural" else 64)
            )
            for name, r in v["high_minus_full"].items():
                assert (
                    abs(
                        r["estimate"]
                        - v["high"][name]["estimate"]
                        + v["full"][name]["estimate"]
                    )
                    < 1e-8
                )
                assert r["high"] >= r["low"] and r["logs"] <= v["logs"]
        p = row["panels"]["natural"]
        print(
            e,
            *[
                round(p["high_minus_full"][k]["estimate"] * 100, 2)
                for k in ("PDMS", "progress", "F", "stable_pair")
            ],
        )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("result", type=Path)
    args.add_argument("--src", type=Path)
    args.add_argument("--end", type=int)
    v = args.parse_args()
    if v.src:
        assert 100 <= v.end <= 200 and v.end % 10 == 0
        table = [extract(v.src, j) for j in range(100, v.end + 1, 10)]
        verify(table)
        v.result.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
    else:
        verify(json.loads(v.result.read_bytes()))
