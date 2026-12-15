"""Run an unchanged A or endpoint B on one explicitly admitted replacement pod."""

import argparse
import json
from pathlib import Path
import socket
from unittest.mock import patch

from anchor_explore import digest, unchanged
from bc_expand import bind
import human_a_v1_hug_runtime as a
import human_endpoint_hug as b

TASK = Path(__file__).resolve().parents[2]
ADMISSION = TASK / "records/dlc-rotation-dec07/admission"
OLD_A = "c4-e4-human-a-v1-closure-conditional"
OLD_POOL = TASK.parents[1] / "compute-pool/pools/main"


def ready(job):
    if socket.gethostname() != job + "-master-0":
        raise ValueError("Physical rollout is limited to its authorized signed worker")
    root = ADMISSION / job
    published = root / "admission-ready.json"
    admit = json.loads(published.read_bytes())
    proof = Path(admit["proof"])
    if (admit["status"] != "ADMITTED_REAL_16" or admit["job"] != job or proof != root / "real16-probe.json"
            or digest(proof) != admit["probe_sha256"]):
        raise ValueError("This named replacement did not pass the real scoped 16-PPU gate")
    return published


def migrated_a(job, authority):
    migration = a.replay.HOME / "new-node-migration.json"
    contents = json.loads(migration.read_bytes())
    historical = TASK / contents["archived_old_task"]["path"]
    if (contents["original_ID"] != OLD_A or contents["new_job"] != job or bind(historical) != contents["archived_old_task"]
            or not contents["unclaimed_old_full_never_executed"] or (OLD_POOL / "tasks" / (OLD_A + ".json")).is_file()
            or (OLD_POOL / "claims" / OLD_A).exists() or (OLD_POOL / "results" / (OLD_A + ".json")).exists()):
        raise ValueError("The prior conditional full replay was not safely retired before migration")
    unchanged(a.replay.HOME / "actual-replacement-job.json", {"old_and_new_policy_unchanged": bind(migration),
              "scoped_node_accepted": bind(authority)})
    with patch.object(a.replay, "NODE", job):
        a.main("full")


def endpoint_b(job, authority):
    unchanged(b.HOME / "endpoint-scoped-replacement-binding.json", {"current_node": job, "scoped_node_accepted": bind(authority),
              "immutable_original_endpoint_actor": bind(b.AUTHORITY), "only_this_one_formal_run": True})
    with patch.object(b, "NODES", (job,)):
        b.run("full", job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("A", "B"))
    parser.add_argument("job")
    command = parser.parse_args()
    admission = ready(command.job)
    (migrated_a if command.role == "A" else endpoint_b)(command.job, admission)
