"""Open native confirmation feedback only after verifying the complete choices lock."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import scipy

from driver import COVERAGE, NUMERICAL, PREDICT, PROTOCOL, runtime, save_npz
from endpoints import endpoint_arrays
from packets import IN, LOCK, OUT, ROOT, ROSTER, STUDY, digest, fresh_paths, fresh_public, load, require, save, valid_truth


def verified_prediction():
    lock = load(LOCK)
    require(lock["status"] == "accepted" and lock["n"] == 67 and lock["recordings"] == 33
            and lock["fresh_test_prediction_file"] == str(PREDICT.relative_to(ROOT))
            and lock["fresh_test_prediction_sha256"] == digest(PREDICT) and lock["frozen_arrays_sha256"] == digest(NUMERICAL)
            and lock["training_coverage_sha256"] == digest(COVERAGE) and lock["protocol_sha256"] == digest(PROTOCOL),
            "The complete blind prediction lock must validate before native confirmation evaluation")
    pred = load(PREDICT)
    pubs, receipt = fresh_public("test", load(ROSTER))
    require(lock["fresh_test_public_sha256"] == digest(receipt) and len(pred["rows"]) == len(pubs) == 67
            and [r["id"] for r in pred["rows"]] == [p["id"] for p, _ in pubs], "Blind choices do not bind public test acceptance")
    return lock, pred, pubs


def archive(folder, output):
    with NamedTemporaryFile(dir=output.parent, prefix="anon", suffix=".zip") as tmp:
        with ZipFile(tmp.name, "w", compression=ZIP_DEFLATED) as z:
            for path in sorted(folder.iterdir()):
                z.write(path, path.name)
        with ZipFile(tmp.name) as z:
            require(z.testzip() is None, "Reproduction ZIP checksum failed")
        try:
            os.link(tmp.name, output)
        except FileExistsError:
            with ZipFile(output) as old, ZipFile(tmp.name) as new:
                require(old.namelist() == new.namelist() and all(old.read(k) == new.read(k) for k in new.namelist()),
                        "Reproduction bundle already exists with different content")


def main():
    run = runtime("evaluate-revealed")
    lock, pred, pubs = verified_prediction()
    targets, receipt = fresh_paths("truth", "test", load(ROSTER))
    binding = {"prediction_lock_sha256": digest(LOCK), "test_public_acceptance_sha256": lock["fresh_test_public_sha256"],
               "test_prediction_sha256": lock["fresh_test_prediction_sha256"]}
    y = []
    for p, sha in pubs:
        private = load(targets[p["id"]][0])
        require(private["source"]["gate"] == binding and private["native_calls"] == 60,
                f"Native truth did not use this prediction lock: {p['id']}")
        y.append(valid_truth(private, p, sha))
    y = np.stack(y)
    with np.load(NUMERICAL, allow_pickle=False) as stream:
        a = {k: stream[k] for k in stream.files}
    for key in pred["methods"]:
        for attr, saved in [("choices", "picks"), ("progress_restricted_choices", "restricted")]:
            require(np.array_equal(a[f"{saved}__{key}"], np.asarray([r[attr][key] for r in pred["rows"]]).T),
                    f"Anonymous numerical selections differ from the original lock: {key} {attr}")
    endpoints = endpoint_arrays(a, y, pred["methods"])
    save(OUT / "summary.json", {**endpoints, "runtime": run, "blind_binding": binding,
                               "native_confirmation_receipt_sha256": digest(receipt), "training_coverage_sha256": digest(COVERAGE)})
    folder = OUT / "anonymous-reproduction"
    folder.mkdir(exist_ok=True)
    save_npz(folder / "board.npz", **a, test_truth=y)
    save(folder / "endpoints.json", endpoints)
    training = load(COVERAGE)
    save(folder / "training-coverage.json", {k: training[k] for k in ["modes", "seeds", "budgets", "fixed_original_slot", "train_cases",
                                                                      "test_cases", "train_recordings", "test_recordings", "method_audits",
                                                                      "minimum_initial_certificates_train", "initial_certificates_test"]})
    for src in [*(Path(__file__).parent / name for name in ["reproduce.py", "endpoints.py", "model.py"]),
                *(STUDY / "src" / name for name in ["acquisition.py", "acquisition_api.py", "hug_geometry.py"])]:
        shutil.copyfile(src, folder / src.name)
    (folder / "requirements.txt").write_text(f"numpy=={np.__version__}\nscipy=={scipy.__version__}\n")
    (folder / "README.md").write_text("""# Anonymous downstream selection: numerical reproduction

The 90 development anchors and 67 confirmation anchors are represented by public numeric rear-axle paths and six scripts. Recording codes are anonymous integers used only for balanced ordering and paired bootstrap estimation. There are no source recording strings or raw trajectories from unobserved actors. The numerical targets are already computed native binary feedback, so this reproduces acquisition, learning and scoring from their published responses. Native physical replay and submitted models are outside this bundle.

Use Python 3.12 with the attached NumPy and SciPy versions. From this folder run:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B reproduce.py --workers 8

The script recomputes all public features and certificates, the 16 recording-balanced streams, all masks and 242 learner fits, frozen original and 80% forward-progress-restricted choices, and all paired endpoints. Label provenance is 0 for unavailable, 1 for paid feedback, 2 for a subsequent certificate and 3 for a free initial certificate. Training labels are -1 unknown, 0 success and 1 failure. Initial certificates and control aliases use the same rules for every budget method. Every method shares the same L2 logistic fit. Modes at 384, 768 and 1536 refer to actual single binary cell purchases rather than simulated physical wall time.
""")
    result = subprocess.run([sys.executable, "-B", str(folder / "reproduce.py"), "--workers", "8"], cwd=folder, text=True,
                            check=True, capture_output=True)
    verified = json.loads(result.stdout)
    require(verified["status"] == "accepted" and verified["student_refits"] == 242, "Anonymous reproduction was incomplete")
    save(folder / "reproduced.json", verified)
    zipped = OUT / "anonymous-reproduction.zip"
    archive(folder, zipped)
    save(OUT / "ACCEPTED.json", {"status": "accepted", "summary_sha256": digest(OUT / "summary.json"),
                                 "reproduction_zip_sha256": digest(zipped), "anonymous_reproduction": verified, "runtime": run})
    print("Endpoint and numerical attachment accepted", digest(OUT / "ACCEPTED.json"), flush=True)


if __name__ == "__main__":
    main()
