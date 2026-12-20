"""Independent aggregate checks. No training data, NAVSIM or inference hardware required."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads(
        (ROOT / (name + ".json")).read_bytes(),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
    )


def close(a, b):
    assert math.isclose(a, b, abs_tol=1e-8), (a, b)


def main():
    seen = set()
    for line in (ROOT / "files.sha256").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert f not in seen and not Path(f).is_absolute() and ".." not in Path(f).parts
        assert h == sha(ROOT / f)
        seen.add(f)
    assert seen == {
        x.relative_to(ROOT).as_posix()
        for x in ROOT.rglob("*")
        if x.is_file() and x.name != "files.sha256" and "__pycache__" not in x.parts
    }
    arms = ["A", "B", "D0"]
    steps = [32, 64, 128, 160, 192]
    r = read("report")
    matched = read("matched")
    for arm in ["D0", "B"]:
        x = read("parity-" + arm)
        assert x["arm"] == arm and any(
            a["graph"] and 0 <= a["grad_relative_l2"] < 0.004 for a in x["modes"]
        )
    for m in arms:
        a = read("public/" + m)
        b = read("../grpo/training/" + m)
        assert a["curve"] == sha(ROOT / "public" / (m + ".csv"))
        with (ROOT / "public" / (m + ".csv")).open() as f:
            assert [int(t["step"]) for t in csv.DictReader(f)] == list(range(1, 193))
        assert a["finish"]["step"] == 192
        c, d = a["config"].copy(), b["config"].copy()
        x, y = c.pop("settings").copy(), d.pop("settings").copy()
        assert c == d
        k = "grpo_min_sampling_denoising_std"
        assert x.pop(k) == 0.01 and y.pop(k) == 0.04
        assert x.pop("teacher_min_sampling_denoising_std") == 0.04
        assert x.pop("intervention") == sha(ROOT / "code/paired_floor.py")
        assert x.pop("tuning") == sha(ROOT / "code/protocol.md")
        assert x == y
        for t in steps:
            s = str(t)
            u, v = a["aggregate"][s], b["aggregate"][s]
            assert u["rl_calls"] == v["rl_calls"] == t * 1024 and u["fallback"] == 0
            for k, z in r["train"][m][s].items():
                close(u["mean"][k] - v["mean"][k], z)
            for j in range(2):
                result = read("single-" + str(j))
                assert result["policies"][m + "-" + s]["weight"] == u["weights"]
                tab = result["changes"][s]
                for b0 in ("A", "B"):
                    for k, w in tab["interaction_vs_" + b0].items():
                        close(
                            tab["low_vs_" + b0][k][0] - tab["base_vs_" + b0][k][0], w[0]
                        )
                        close(
                            tab["D0_treatment"][k][0] - tab[b0 + "_treatment"][k][0],
                            w[0],
                        )
    for i, sub in enumerate(["pools", "repeat"]):
        q = r["control"][i]
        x = matched[sub]
        assert (
            q["frames"] == x["frames"] == [256, 992][i]
            and q["logs"] == x["logs"] == [13, 31][i]
        )
        for level in ("base", "low"):
            assert x["source"][level] == q["inputs"][level + "D0"]
            cp = q["policies"][level + "D0"]
            for j, k in [("prior", "fixed"), ("rotation", "rotation")]:
                assert (
                    0 <= x[level][j + "_count90"][0] <= x[level][j + "_count"][0] <= 8
                )
                assert x[level][j + "_count90"][0] <= cp[k + "_classes90"][0] + 1e-9
                assert (
                    0 <= x[level][j + "_rate90"][0] <= x[level][j + "_rate"][0] <= 100
                )
            assert 0 <= cp["stable90"][0] <= cp["stable"][0] <= cp["pair"][0] <= 100
        for m in arms:
            for k, v in q["changes"][m + "_treatment"].items():
                close(
                    v[0],
                    q["policies"]["low" + m][k][0] - q["policies"]["base" + m][k][0],
                )
        for a, b in (("low", "base"), ("low", "initial"), ("base", "initial")):
            for k, v in x[a + "_minus_" + b].items():
                close(x[a][k][0] - x[b][k][0], v[0])
    print(
        "PASS 3 arms, 589824 scored draws, both panels, matched coverage and all evaluation steps"
    )


if __name__ == "__main__":
    assert __debug__
    main()
