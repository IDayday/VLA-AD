"""Submit the two formal CPU stages to the admitted production queue."""
from pathlib import Path
import subprocess

from driver import JOB_ID, PROTOCOL, sources
from packets import FRESH, IN, ROOT, STUDY, digest, load, require, save

POOL = Path("/mnt/workspace/compute-pool/bin/pool")
MARKER = "/dev/shm/icml2027-sparse-feedback-1201-admitted"
GROUP = "icml27-driving"
FIT = "icml27-driving-1201-review-learning-blind-fit-v1"
EVALUATE = "icml27-driving-1201-review-learning-evaluate-v1"


def stage(ident, name, conditions, after=()):
    command = [str(POOL), "submit", "--id", ident, "--group", GROUP, "--cwd", str(ROOT), "--priority", "17",
               "--gpus", "0", "--cpus", "8", "--mem-gb", "32", "--no-fill", "--require-path", MARKER,
               "--timeout-seconds", "1800"]
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"]:
        command += ["--env", f"{key}=1"]
    for condition in conditions:
        command += ["--require-status", f"{condition}=accepted"]
    for dependency in after:
        command += ["--after", dependency]
    for path in [*sources(), PROTOCOL, Path(__file__).resolve()]:
        command += ["--code", str(path)]
    result = subprocess.run([*command, "--", "{python}", "-B", *name], cwd=ROOT, text=True, check=True, capture_output=True)
    import json
    release = json.loads(result.stdout)
    require(release["id"] == ident and release["resources"]["gpus"] == 0, "Wrong production submission receipt")
    save(ROOT / "logs/learning" / (ident + ".json"), {"task": release, "expected_job_id": JOB_ID,
                                                     "source_protocol_sha256": digest(PROTOCOL)})
    print(ident, release["submitted"], flush=True)


if __name__ == "__main__":
    node = load(STUDY / "monitor" / ("admitted-" + JOB_ID + ".json"))
    require(node["job"] == JOB_ID and node["hostname"] == JOB_ID + "-master-0", "Shared node admission is unavailable")
    stage(FIT, ["src/learning/driver.py", "fit-blind", "--workers", "8"],
          [FRESH / "public/train/ACCEPTED.json", FRESH / "public/test/ACCEPTED.json", FRESH / "truth/train/ACCEPTED.json"])
    stage(EVALUATE, ["src/learning/evaluate.py"], [IN / "PREDICTIONS_LOCK.json", FRESH / "truth/test/ACCEPTED.json"], [FIT])
