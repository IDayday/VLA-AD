"""Bind the author follow-up to the existing admitted job and untouched bundle."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from analyze import analyze, digest, require, write

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "results/learning"
OUTPUT = ROOT / "results/secondary-learning"
SOURCE = ROOT.parent / "1201-submission-study/src"
JOB = "dlcapsaa397jh5ti"


def main():
    sys.path.append(str(SOURCE))
    from dlc_scope import require as verify_node

    job, host = verify_node()
    require((job, host) == (JOB, JOB + "-master-0"), "Author CPU job is restricted to the first admitted DLC worker")
    p = ORIGINAL / "ACCEPTED.json"
    v = json.loads(p.read_text())
    archive = ORIGINAL / "anonymous-reproduction.zip"
    frozen = ORIGINAL / "anonymous-reproduction"
    require(v["status"] == "accepted" and digest(archive) == v["reproduction_zip_sha256"], "Original package verification failed")
    checks = {}
    with ZipFile(archive) as z:
        for name in ["board.npz", "endpoints.json", "endpoints.py", "model.py", "acquisition.py", "acquisition_api.py", "hug_geometry.py"]:
            checks[name] = sha256(z.read(name)).hexdigest()
            require(digest(frozen / name) == checks[name], f"Original extracted member differs from the submitted archive: {name}")
    report = analyze(frozen, OUTPUT, workers=6)
    require(checks["board.npz"] == report["board_sha256"], "DLC numerical board binding mismatch")
    receipt = {"status": "accepted", "runtime": {"JobId": job, "hostname": host, "cpu_workers": 6},
               "original_acceptance_sha256": digest(p), "original_zip_sha256": digest(archive),
               "input_sha256": checks, "protocol_sha256": digest(OUTPUT / "PROTOCOL.md"),
               "implementation_sha256": digest(Path(__file__).with_name("analyze.py")),
               "summary_sha256": digest(OUTPUT / "summary.json"), "outputs_sha256": report["outputs_sha256"],
               "native_feedback_added": 0, "heldout_fits": 0, "source_refits": 16}
    write(OUTPUT / "ACCEPTED.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
