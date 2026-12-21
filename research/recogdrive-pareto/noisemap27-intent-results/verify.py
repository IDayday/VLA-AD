"""Offline checks over published result identities, counts, deltas and splits."""

import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / "data" / f"{name}.json").read_bytes())


def close(a, b, tol=1e-5):
    assert abs(a - b) < tol, (a, b)


t = read("teacher27")
idn = read("identity")
assert (
    idn["equal"]
    and idn["tensors"] == 562
    and idn["forced_checks"] == 32
    and idn["zero_adapter_max_error"] == 0
)
assert t["generator_sha"] == idn["frozen"]
for m, v in (("D0", 79.72174), ("Dense4096", 86.91592), ("mean32", 93.61788)):
    close(t["levels"][m]["S"][0], v)
parts = t["request_controls"]["mean32_minus_Dense_parts"]
close(
    sum(parts[k][0] for k in ("frequency", "between_logs", "within_log")),
    parts["total"][0],
)
close(
    parts["total"][0], t["levels"]["mean32"]["S"][0] - t["levels"]["Dense4096"]["S"][0]
)
for k in (1, 2, 3, 4, 8, 16, 32):
    for rule in ("winner", "mean", "repeat", "ws"):
        x = t["levels"][f"{rule}{k}"]
        assert x["W90"][0] <= x["W"][0] <= x["F"][0]
        assert x["WS"][0] <= x["S"][0]
        assert x["severe"][0] <= x["low60"][0]

targets = read("targets")
assert targets["frames"] == 32768 and targets["covered_frames"] == 58
assert sum(targets["by_request_0_to_7"]) == targets["pairs"] == 60
for mode in ("good", "control"):
    a = read(mode)
    b = read("smoke-" + mode)
    assert a["meta"]["target_sha"] == read("good")["meta"]["target_sha"]
    assert a["meta"]["generator_sha"] == idn["frozen"]
    assert a["meta"]["seed"] == 19 and a["meta"]["batch"] == 16
    assert b["meta"]["steps"] == 2 and a["curve"][-1]["step"] == 1024
    assert b["curve"][0]["grad_norm"] > 0 and a["curve"][0]["grad_norm"] > 0
    assert all(math.isfinite(y) for p in a["curve"] for y in p.values())

for part, n, g0, d0 in (("forced", 256, 567, 2514), ("extra", 992, 3049, 13400)):
    d = read("coverage-" + part)
    assert d["frames"] == n and len(d["keys"]) == 8
    assert d["weights"]["off"] == idn["archive"]
    for k in ("good", "control"):
        assert d["weights"][k] == read(k)["sha"]
    for actor, v in d["actors"].items():
        assert v["paired"]["stable8"][0] <= v["paired"]["stable2"][0]
        for ref in ("vs_g0_two", "vs_d0_two", "vs_d0_eight"):
            r = v[ref]
            for kind in ("rare", "all"):
                total = r["total"][kind]
                for k, b in total.items():
                    assert b == sum(p[kind][k] for p in r["by_request"])
                assert total["old"] == total["kept"] + total["lost"]
                assert total["lost"] == sum(
                    total["lost_" + k] for k in ("failed", "wrong", "under90")
                )
                assert total["recovered_other_key"] <= total["lost"]
                if kind == "all":
                    assert total["now"] == total["kept"] + total["added"]
                    if ref == "vs_g0_two":
                        assert total["old"] == g0
                    if ref == "vs_d0_eight":
                        assert total["old"] == d0
    if part == "forced":
        close(d["actors"]["off"]["paired"]["stable2"][0], 67.17, 0.005)
        close(d["actors"]["neg"]["paired"]["stable2"][0], 1.71, 0.005)
print("PASS feedback, paired support, forced replay and retained denominators")

inner, panel, lock = map(read, ("inner", "panel", "lock"))
close(inner["levels"]["Dense4096"]["S"][0], 89.52110, 0.00005)
close(panel["levels"]["Dense4096"]["S"][0], 86.91592, 0.00005)
assert inner["weights"] == panel["weights"] == lock["weights"]
arms = ["value", "winner", "regret"]
assert lock["primary"] == max(arms, key=lambda k: inner["levels"][k]["S"][0])
for k in arms:
    r = read(k)
    assert r["sha"] == lock["weights"][k]
    assert r["meta"]["source"]["seed"] == 19
    assert [x["step"] for x in r["history"]] == list(range(512, 4097, 512))
    close(max(x["S"] for x in r["history"]), inner["levels"][k]["S"][0], 0.00005)
    for report in (inner, panel):
        close(sum(x[0] for x in report["share"][k].values()), 100)
        change = report["vs_Dense4096"][k]
        close(change["S"][0], change["gained"][0] - change["given_back"][0])
print("PASS lock and three routing arms", lock["primary"])

d = read("delivery")
assert d["lock"] == lock and d["archive"]["max_abs"] <= 2e-6
assert d["keys"] == read("coverage-forced")["keys"]
assert all(
    d["weights"][k] == v
    for k, v in (lock["weights"] | read("coverage-forced")["weights"]).items()
)
s = d["splits"]
close(
    s["old"]["levels"]["Dense4096/off"]["S"][0], d["archive"]["live1"]["S"][0], 0.0002
)
for split, v in s.items():
    assert len(v["levels"]) == 15
    for edge, change in v["deltas"].items():
        a, b = edge.split(" minus ")
        for k in ("S", "WS", "W", "F", "severe", "P", "TTC"):
            close(change[k][0], v["levels"][a][k][0] - v["levels"][b][k][0])
        close(change["S"][0], change["gained"][0] - change["given_back"][0])
        close(
            change["severe"][0], change["added_severe"][0] - change["removed_severe"][0]
        )
for k in s["all"]["levels"]:
    for kind in ("request", "executed"):
        close(sum(v[0] for v in d["distribution"][k][kind].values()), 100)
    for metric in ("S", "WS", "F", "W", "severe"):
        x = [s[r]["levels"][k][metric][0] for r in ("91", "137", "old", "new", "all")]
        close(x[2], (x[0] + x[1]) / 2)
        close(x[4], (x[2] + 3 * x[3]) / 4)
for mode in ("parent", "off", "good"):
    p = read("profile-" + mode)
    assert p["frames"] == 256 and p["peak_MiB"] > 0
    v = p["stages_ms"]
    close(v["total"][0], sum(v[k][0] for k in v if k != "total"))
print(
    "PASS independent single-decode calls, old-key replication, new-key weighting and costs"
)

red = read("p2/redraw")
assert set(red) == {"D0-S", "D0-R", "neg-S", "neg-R"}
for key, second in red.items():
    x = read("p2/" + key)
    assert x["seed"] == 19 and x["train"] == 2048 and len(x["arms"]) == 13
    assert x["keys"] == list(range(272000, 272016)) and second["keys"] == d["keys"][2:]
    assert x["generator"] == d["weights"]["off" if key.startswith("D0") else "neg"]
    assert not set(x["eval_keys"]) & set(x["keys"])
    if key.startswith("D0"):
        close(x["start"]["S"][0], t["levels"]["D0"]["S"][0])
    for name, arm in x["arms"].items():
        assert arm["feedback"] == 32768
        assert list(map(int, arm["curve"])) == list(range(0, 32769, 4096))
        v = [m[0] for m in arm["curve"].values()]
        close(v[0], x["start"]["S"][0])
        close(v[-1] - v[0], arm["levels"]["gain"][0])
        close((sum(v) - 0.5 * (v[-1] + v[0])) / 8, arm["levels"]["avgS"][0])
        stat = arm["diagnostics"]
        close(stat["unvisited_loss"] + stat["identification_loss"], stat["total_loss"])
        if name in ("P1", "P1_ind"):
            close(stat["paired_estimator_trace"], stat["uniform_same_policy_trace"])
    for q in (x, second):
        for edge, delta in q["paired"].items():
            u, v = edge.split(" minus ")

            def score(k):
                if q is second:
                    return second["levels"][k]["S"][0]
                return (x["start"] if k == "start" else x["arms"][k]["levels"])["S"][0]

            close(score(u) - score(v), delta["S"][0])
print("PASS 52 masked training runs and six-key readouts")
