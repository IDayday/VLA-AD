"""Use the official Evaluator to aggregate all five verified AlpaSim shards."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
TEAM = Path("/mnt/data/alpasim/0.197.0-ppu22")
sys.path[:0] = [str(TEAM/"1121-first-baselines/code"),str(TEAM/"config/nurec-ppu"),"/mnt/workspace/compute-pool"]
from aggregate_campaign import aggregate
from campaign import use_common_torch
from poollib.common import atomic, read, sha


def main():
    use_common_torch()
    plan = read(ROOT/"plan.json")
    seed = plan["seed"]
    rows = []
    evaluators = {}
    versions = set()
    for item in plan["alpasim"]:
        shard = item["shard"]
        roster = read(item["path"])
        assert sha(item["path"]) == item["sha256"]
        accepted = read(ROOT/"records"/f"alpasim-{shard:02}.json")
        assert (accepted["status"],accepted["seed"],accepted["coverage"],accepted["checkpoint"]) == (
            "PASS",seed,len(roster),plan["checkpoint"])
        out = Path(accepted["output"])
        verified = read(out/"checks/p00/verified.json")
        cases = read(out/"eval/p00.json")["rows"]
        assert {r["rollout_uuid"] for r in cases} == {r["uuid"] for r in verified["cases"]}
        assert len(cases) == 175 and {r["clip_id"] for r in cases} == {r["clip"] for r in roster}
        assert all(r["seed"] == seed for r in cases)
        assert verified["navigation"] == "recorded" and verified["candidates"] == 1
        versions.add(tuple(verified["versions"]))
        config = next((out/"eval").glob("rank-*/setup/eval-config.yaml"))
        assert sha(config) == verified["evaluator"]
        evaluators[verified["evaluator"]] = config
        rows.extend(cases)
    assert len(rows) == len({r["clip_id"] for r in rows}) == len({r["rollout_uuid"] for r in rows}) == 875
    assert len(evaluators) == len(versions) == 1
    metrics = aggregate(rows, ROOT/"official-alpasim",next(iter(evaluators.values())))
    atomic(ROOT/"records/alpasim-accepted.json",dict(status="PASS",seed=seed,checkpoint=plan["checkpoint"],
           coverage=len(rows),metrics=metrics,evaluator=next(iter(evaluators)),versions=list(versions)[0]))
    print(json.dumps(metrics,ensure_ascii=False))


if __name__ == "__main__":
    main()
