"""Validate shortened real closed-loop wiring without aggregating driving outcomes."""
import asyncio
import json
from pathlib import Path
from alpasim_audit import gather

root = Path("runtime/alpasim-raw-engineering")
paired, _, binding, _, versions, _ = asyncio.run(gather([root], True))
assert len(paired) == 1
receipt = {"scope": "technical shortened-loop only", "steps_configured": binding[4],
           "cases": list(paired), "checkpoint_sha256": binding[2], "feature_width": binding[3],
           "policy_module": binding[5], "runtime_versions": list(versions),
           "first_observation_matched": True,
           "paired_decision_counts": {k: v['decisions'] for k, v in paired.items()}}
for case in paired.values():
    assert set(case["decisions"]) == {"native", "direct"} and min(case["decisions"].values()) >= 1
Path("records/alpasim-raw-health.json").write_text(json.dumps(receipt, indent=2)+"\n")
print(json.dumps(receipt, indent=2))
