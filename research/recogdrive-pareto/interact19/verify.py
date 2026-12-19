"""Check anonymized totals offline with Python 3.10 or newer."""

import json
from pathlib import Path

d = json.loads(Path(__file__).with_name("benchmark.json").read_text())
assert d["survey"]["road"]["frames"] + d["survey"]["mixed"]["frames"] == 3076
assert d["crossing"]["accepted"] == {"upstream": 6}
for name, n in [("dev", 249), ("hold", 391), ("fresh", 41)]:
    s = d[name]
    assert s["road_frames"] == n and s["logs"] <= s["active"] <= s["screened"] <= n
    assert all(sum(s[k].values()) == s["retained"] for k in ("grades", "source", "action", "evidence"))
    assert s["grades"]["strict"] == s["action"]["follow"]
    assert sum(s["budget"]) >= s["retained"] and s["max_error"] <= 1e-6 and s["min_gap_m"] >= 0.1
    for m, a in s["counts"].items():
        assert a["paced"] <= a["nominal"] <= a["choice"] <= a["follow"] <= s["active"]
        assert a["paced_traffic"] <= a["paced"] and a["blocked"] <= a["both"] <= a["passed"]
        for key, value in a.items():
            assert (
                s["counts"]["all"][key]
                >= s["counts"]["joint"][key]
                >= max(s["counts"][q][key] for q in ("old", "time"))
            )
            for t in ["moving", "cruise"]:
                assert s[t]["counts"][m][key] <= min(s[t]["frames"], value)
    for metric, pair in s["paired"].items():
        delta = s["counts"]["all"][metric] - s["counts"]["old"][metric]
        assert delta == pair["gained"] and not pair["lost"] and pair["logs_with_gain"] <= delta
        assert abs(pair["delta_pp"] - 100 * delta / s["active"]) < 0.00051
    print(
        name,
        s["active"],
        {
            k: (s["counts"]["old"][k], s["counts"]["all"][k])
            for k in ["choice", "paced", "both", "gap_pair"]
        },
    )
assert d["fresh"]["logs"] == d["fresh"]["active"]
assert d["hold"]["counts"]["all"]["choice"] == 103 and d["hold"]["counts"]["all"]["paced"] == 63
assert (
    d["hold"]["moving"]["counts"]["old"]["paced"] == d["hold"]["moving"]["counts"]["all"]["paced"] == 14
)
print("Verified public totals and paired differences.")
