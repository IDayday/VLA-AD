"""Offline consistency checks for anonymous public statistics, using Python only."""

import json
from pathlib import Path


def main():
    a = json.loads(Path(__file__).with_name("summary.json").read_text())
    assert len(a["names"]) == 8
    n = a["run"]["source"]
    assert n == 103288

    def check(table):
        h = table["frames_by_classes"]
        assert len(h) == 9 and sum(h) == n
        assert table["review"] + sum(table["ids"]) == table["records"]
        assert table["paired_frames"] == sum(h[2:]) and table["three_plus"] == sum(h[3:])
        assert sum(table["scenes"]) == sum(j * v for j, v in enumerate(h))
        assert all(row[j] == table["scenes"][j] for j, row in enumerate(table["coexist"]))
        assert table["coexist"] == [list(k) for k in zip(*table["coexist"])]

    for obj in a["v2"].values():
        check(obj)
    for k in ["shape_plan", "shape_tracked", "primary", "pace"]:
        check(a["round"][k])
    for k in ["drive_plan_shape", "grid_shape", "grid_tracked", "grid_own_tracked"]:
        check(a[k])
    for v in a["by_source"].values():
        for table in v.values():
            check(table)
    for v in a["v1"].values():
        check(v)
    s = a["inventory"]["sizes"]
    g = a["inventory"]["source_stats"]["grid"]
    assert g["sta_input"] == s["sta"]["exact"] == 2608154
    assert g["previous_kept"] + g["new_kept"] == s["grid_own"]["exact"] == 4127623
    assert g["sta_strict"] == 492258 and g["sta_kept"] <= g["sta_strict"]
    assert s["grid"]["exact"] == s["grid_own"]["exact"] + g["sta_kept"]
    assert (
        sum(s[k]["records"] for k in ["grid", "archive", "full", "behavior", "interaction"])
        == s["v2"]["records"]
    )
    assert s["v2"]["exact"] == a["v2"]["all"]["records"] == 6645885
    for k in ("v2", "v2_strict"):
        x = s[k]
        assert x["sta_match"] + x["gt_match"] + x["outside_both"] == x["exact"]
    assert s["v2"]["outside_both"] == a["v2"]["outside"]["records"] == 6165851
    assert s["v2_strict"]["outside_both"] == a["v2"]["outside_strict"]["records"]
    assert (
        s["v2"]["exact"] - s["through_behavior"]["exact"]
        == a["by_source"]["interaction"]["new_tracked"]["records"]
    )
    c = a["checks"]
    assert sum(c["review"]) == s["v2"]["exact"] and c["review"][0] == a["v2"]["all"]["with_id"]
    assert sum(c["uncertain_by_reason"]) == sum(c["review"][1:])
    assert (
        c["all_lane_changes_conditional"]
        and a["v2"]["strict"]["ids"][4] == a["v2"]["strict"]["ids"][6] == 0
    )
    assert [sum(row) for row in c["map_shape_matrix"]] == a["v2"]["all"]["ids"] + [a["v2"]["all"]["review"]]
    assert sum(map(sum, a["round"]["tracked_by_primary"])) == a["run"]["ledger"]["labels"] == 144088
    assert a["run"]["errors"] == 0 and a["run"]["ledger"]["processed"] == a["run"]["queue"] == 11993
    assert c["turn_sensitivity"][1]["assigned"] == c["review"][0]
    for x in a["matched_shape"].values():
        for k in ["published", "v2_outside"]:
            assert abs(100 * x[k]["expected_multi"] / x["shared_frames"] - x[k]["share_pct"]) < 0.001
    print("OK: sources, exact matches, overlap, coverage, class masks and paired counts")


if __name__ == "__main__":
    main()
