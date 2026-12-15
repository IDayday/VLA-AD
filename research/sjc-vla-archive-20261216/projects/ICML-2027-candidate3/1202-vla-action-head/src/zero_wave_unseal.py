"""Record the first authorized opening of each fully verified external benchmark."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from chainflow_85k import as_json, digest, published, read


TASK = Path(__file__).resolve().parents[1]
ROOT = TASK / "evidence/zero_wave"
ARMS = ("il_base", "action_head")
SPECS = {"hug": ("pairs", 2180, "ACCEPTANCE.json", "PASS_HUGSIM_PAIRED_COVERAGE"),
         "alpa": ("episodes", 5250, "VERIFIED.json", "PASS_ALPASIM_ROLLOUT_COVERAGE")}


def run(name):
    measure, count, payload, expected = SPECS[name]
    gate = ROOT / f"{name}-full-coverage-ready.json"
    sealed = TASK / "runs" / f"zero_wave_{name}_full" / payload
    schedule = TASK / "cache/zero_wave" / f"{name}-full-waves.json"
    verified = read(gate)
    if (verified["status"], verified["scope"], verified["world"], verified[measure],
            verified["schedule_sha256"], Path(verified["private_acceptance"]).resolve()) != (
            "PASS", "full", 16, count, digest(schedule), sealed.resolve()):
        raise ValueError("Only the full original external verifier can release its score")
    stamp = {"scope": "full", measure: count, "gate_sha256": digest(gate), "schedule_sha256": digest(schedule),
             "metrics_sha256": digest(sealed), "benchmark": name}
    ledger = ROOT / f"{name}-open-stamp.json"
    if ledger.is_file():
        first = read(ledger)
        if first["input"] != stamp:
            raise ValueError("External results changed after the authorized opening")
    else:
        first = {"status": "PASS", "input": stamp, "opened_at_utc": datetime.now(UTC).isoformat()}
        published(ledger, as_json(first))
    score = read(sealed)
    plan = score["plan_sha256"] if name == "hug" else score["plan"]["sha256"]
    if (score["status"], score["scope"], score[measure], plan) != (expected, "full", count, verified["plan_sha256"]):
        raise ValueError("The opened metrics do not come from the original full benchmark")
    if name == "hug":
        if score["device_count"] != 16 or score["episodes"] != 2 * count:
            raise ValueError("Missing paired HUGSIM metrics")
        results = score["aggregates"]
    else:
        results = {arm: score[arm] for arm in ARMS}
        if any("all-seeds" not in ar for ar in results.values()):
            raise ValueError("Missing AlpaSim arm-level original aggregation")
    published(ROOT / f"{name}-opened.json", as_json({**first, "original": str(sealed), "results": results}))
    print(f"{name} opened with the full original evaluator receipt", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", choices=tuple(SPECS))
    run(p.parse_args().benchmark)
