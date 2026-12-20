"""Recompute paired and pool diagnostics from the published 2cf6a9b aggregates.

Run python -IB evidence.py to verify evidence.json, or --write to rebuild.
All estimates are log-weighted. Only original paired intervals are copied.
"""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "noisemap21-direct-results"
ARMS = ("mse", "rank", "direct")


def require(ok, context):
    if not ok:
        raise ValueError(context)


def close(x, y):
    require(isclose(x, y, rel_tol=0, abs_tol=2e-5), (x, y))


def same(a, b):
    require(set(a) <= set(b), "metrics missing")
    for metric, numbers in a.items():
        require(len(numbers) == len(b[metric]) == 3, metric)
        for x, y in zip(numbers, b[metric]):
            close(x, y)


def means(row, keys):
    return {m: row[m][0] for m in keys.split()}


def deficit(row):
    # F=1 implies NC, DAC, TTC and comfort all 1, so the remaining
    # score deficit there is (5/12)(1-progress). No such claim for F=0.
    s, r, f = (row[k][0] for k in ("S", "R", "F"))
    passed = f - r
    failed = 100 - f - (s - r)
    close(passed + failed, 100 - s)
    require(0 < f < 100 and min(passed, failed) >= -1e-5, "support")
    return {"pass_shortfall": passed, "fail_shortfall": failed,
            "S_given_pass": 100*r/f, "S_given_fail": 100*(s-r)/(100-f)}


def pool_stats(k, older, current):
    # replay.panel and assess.shots use the very same equal slots and labels.
    # Cross-check baselines and both hindsight selectors, including their CIs.
    for ref in ("D0", "FullR", "V3"):
        same(current[ref], older["one_" + ref])
    for ref in ("oracle_S", "oracle_R"):
        same({m: current[ref][m] for m in current["D0"]}, older[ref])
    available = older["rank"]["W90"][0] + older["rank"]["miss_W90"][0]
    require(0 < available <= 100, "W90 support")
    for row in older.values():
        if "miss_W90" in row:
            close(row["W90"][0]+row["miss_W90"][0], available)
    result = {"supply_W90_pct": available}
    best = current["oracle_S"]
    base = deficit(best)
    for name in (*ARMS, "oracle_S", "oracle_R"):
        row = current[name]
        rate = row["W90"][0]
        require(0 <= rate <= available + 1e-5, "delivery exceeds supply")
        item = means(row, "S R F W P W90")
        part = deficit(row)
        item.update(part)
        item.update(miss_W90_pp=available-rate, capture_W90_pct=100*rate/available)
        gap = best["S"][0] - row["S"][0]
        for field in ("pass_shortfall", "fail_shortfall"):
            item[field+"_minus_oracle_S"] = part[field]-base[field]
        close(gap, item["pass_shortfall_minus_oracle_S"] + item["fail_shortfall_minus_oracle_S"])
        close(gap, row["class_loss"][0]+row["within_loss"][0])
        close(gap, row["regret"][0])
        if k == 8:
            close(row["within_loss"][0], 0)
        if name in ARMS:
            item["class_share_pct"] = 100*row["class_loss"][0]/gap
            item["fail_net_share_pct"] = 100*item["fail_shortfall_minus_oracle_S"]/gap
        item["paired_loss"] = {m: row[m] for m in ("class_loss", "within_loss", "regret")}
        result[name] = item
    return result


def validation(curves):
    require(len(curves) == 18, "incomplete fits")
    result = {}
    for kind in ("one", "pool"):
        for arm in ARMS:
            top, error, best_scores, final_scores = [], [], [], []
            for seed in (19, 37, 71):
                row = curves[f"{kind}-{arm}-{seed}"]
                seq = row["validation_S_MSE"]
                require(len(seq) == len(row["train_objective"]) == 24, "epochs")
                t = max(range(24), key=lambda i: (seq[i][0], -seq[i][1]))
                e = max(range(24), key=lambda i: (-seq[i][1], seq[i][0]))
                require(t+1 == row["top1"]["epoch"] and e+1 == row["error"]["epoch"], "selection")
                top.append(t+1)
                error.append(e+1)
                best_scores.append(100*seq[t][0])
                final_scores.append(100*seq[-1][0])
            result[f"{kind}-{arm}"] = dict(top1_epochs=top, error_epochs=error,
                                            inner_top1_S_mean=mean(best_scores),
                                            inner_last_S_mean=mean(final_scores))
    return result


def build():
    digests = {}

    def read(name):
        content = (DATA / (name + ".json")).read_bytes()
        digests[name] = hashlib.sha256(content).hexdigest()
        return json.loads(content)

    pair, integrity = read("paired"), read("integrity")
    cache, old = read("cache"), read("selection_fair")
    levels = pair["levels"]
    require(old["scope"] == "D0-200 / 256 frames / 13 logs / 4 permutations. All scores x100.", "scope")
    record = {
        "source_sha256": digests,
        "scope": "D0-200, 256 frames, 13 logs. All scores x100. Triples are published mean and 95% interval.",
        "limits": [
            "Live scores cover only the delivered plan. Cached pools use other keys and four permutations.",
            "W90 means F pass, requested class executed, S >= 0.90. Capture is a ratio of log-weighted means.",
            "Shortfalls compare marginal subsets, not matched causes. The two partitions of regret overlap.",
            "No new intervals from aggregate tables. Curve values average three single heads, not the live ensemble.",
            "The upstream shared_* matched_pairs field counts array dimensions and is not used here."
        ],
        "live": {}, "live_shortfalls": {}, "live_paired": {}, "cache": {}, "old_rank_equal": {},
        "inner_validation": validation(read("curves")),
    }
    seen = set()
    for k in (1, 8, 16):
        direct = read(f"direct-{k}")
        for arm in ("D0", "V3", "FullR", *ARMS):
            label = f"{arm}-{k}" if arm in ARMS else arm
            same(direct["levels"][arm], levels[label])
            if arm not in ARMS:
                continue
            info = integrity[label]
            seen.add(info["sha"])
            require(info["arm"] == arm and info["k"] == k and info["keys"] == [91, 137]
                    and info["generated"] == 512*k and info["frames"] == 256
                    and info["scored"] == 512, label)
            if arm != "direct":
                same(direct["direct_minus"][arm], pair["deltas"][f"direct-{k}"][label])
        test = cache["one" if k == 1 else f"pool{k}"]
        current = test["levels"]
        sub = {"mse_top1_minus_error_S": test["stopping_only"]["S"]}
        if k == 1:
            for ref in ("D0", "V3", "FullR"):
                same(current[ref], old["one_call_held16"][ref]["levels"])
            sub.update({arm: means(current[arm], "S R F W P W90") for arm in ARMS})
        else:
            sub.update(pool_stats(k, old["pools"][f"equal_{k}"]["levels"], current))
        record["cache"][str(k)] = sub
    require(len(seen) == 1, "mixed generators")
    for label, row in levels.items():
        record["live"][label] = {m: v[0] for m, v in row.items()}
        record["live_shortfalls"][label] = deficit(row)
    for arm, ref in (
        ("mse-1", "D0"), ("mse-1", "V3"), ("mse-1", "A"), ("mse-1", "IL"),
        ("mse-1", "rank-1"), ("direct-1", "mse-1"), ("direct-1", "rank-1"),
        ("direct-16", "direct-1"), ("direct-16", "mse-1"), ("mse-16", "mse-1"),
        ("direct-16", "mse-16"), ("direct-16", "rank-16"), ("direct-16", "A"),
    ):
        delta = pair["deltas"][arm][ref]
        for field, nums in delta.items():
            close(nums[0], levels[arm][field][0]-levels[ref][field][0])
        record["live_paired"][f"{arm}_minus_{ref}"] = {
            m: delta[m] for m in ("S", "P", "TTC", "W90") if m in delta}
        changes = {m: record["live_shortfalls"][ref][m]-record["live_shortfalls"][arm][m]
                   for m in ("pass_shortfall","fail_shortfall")}
        close(sum(changes.values()),delta["S"][0])
        record["live_paired"][f"{arm}_minus_{ref}"]["points_recovered"] = changes
    for k in (8, 16, 32):
        table = old["pools"][f"equal_{k}"]["levels"]
        rank = table["rank"]
        close(rank["regret_S"][0], table["oracle_S"]["S"][0]-rank["S"][0])
        record["old_rank_equal"][str(k)] = dict(
            means(rank, "S W90 miss_W90 class_loss_S within_loss_S regret_S"),
            oracle_S=table["oracle_S"]["S"][0],
            capture_W90_pct=rank["conditional_W90_pct"])
    return record


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 6) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate evidence.json")
    args = parser.parse_args()
    path = HERE / "evidence.json"
    report = rounded(build())
    if args.write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    require(json.loads(path.read_bytes()) == report, "evidence.json differs")
    print("PASS live summaries, matched cache checks, W90, two deficit partitions, 18 fits")
