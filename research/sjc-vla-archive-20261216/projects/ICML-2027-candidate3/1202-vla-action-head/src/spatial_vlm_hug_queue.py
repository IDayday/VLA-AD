"""Queue the full HUGSIM pipeline behind a score-blind sixteen-card engineering gate."""

import argparse
from collections import Counter
from statistics import median

import queue_job
from spatial_vlm_hug_run import CONFIG, ROOT, TASK
from zero_hug_protocol import assert_file, digest, read, write
from zero_hug_run import pair_root


JOB_GATE = "c3-1202-hug-spatial-16gate-v2"
JOB_AUDIT = "c3-1202-hug-spatial-16gate-audit-v2"
JOB_COVERAGE = "c3-1202-hug-spatial-coverage-v2"
JOB_REPORT = "c3-1202-hug-spatial-report-v2"
ADMISSION = "evidence/hug-spatial/16gate-v2.json"
GATE = ROOT / "gate-v2/proof/wave-00"
OUTPUT = ROOT / "full-v2"
FULL_PLAN = CONFIG / "full-v2.json"
SOURCES = ("src/spatial_vlm_hug_run.sh", "src/spatial_vlm_hug_run.py", "src/spatial_vlm_hug_actor.py",
           "src/spatial_vlm_hug_geometry.py", "src/spatial_vlm_hug_release.py", "configs/hug-spatial/full-v2.json")


def admitted_gate():
    gate = read(GATE / "PASS.json")
    if (gate["status"], gate["scope"], gate["pairs"], gate["admitted_ranks"], gate["plan_sha256"],
            gate["outcomes_used_for_acceptance"]) != (
            "PASS", "gate", 16, list(range(16)), digest(CONFIG/"gate-v2.json"), False):
        raise ValueError("All original-engine mechanical ranks must pass before formal waves")
    return gate


def summarize_gate():
    gate = admitted_gate()
    plan = read(CONFIG / "gate-v2.json")
    rows = [read(GATE / f"rank-{i:02d}" / f"pair-{i:04d}.json") for i in range(16)]
    cases = plan["cases"]
    arms = plan["policies"]
    strict = arms[-1]
    counts = Counter()
    unique_devices = set()
    slots = set()
    for rank, (row, case) in enumerate(zip(rows, cases, strict=True)):
        rank_dir = GATE / f"rank-{rank:02d}"
        launch = read(rank_dir / "DEVICE.json")
        receipt = read(rank_dir / "PASS.json")
        source = pair_root(ROOT / "gate-v2", case) / "PAIR.json"
        pair = read(source)
        if (row["index"] != rank or receipt["indices"] != [rank] or receipt["status"] != "PASS"
                or any(r["plan_sha256"] != gate["plan_sha256"] for r in (launch, receipt, pair))
                or row["pair_sha256"] != digest(source) or pair["device"] != launch["device"]
                or pair["case"] != case or set(pair["episodes"]) != set(arms)):
            raise ValueError(f"Changed mechanical receipt at rank {rank}")
        unique_devices.add(launch["device"]["accelerator_identity"])
        slots.add(launch["device"]["assigned_slot"])
        counts[case["dataset"]] += row["coverage"][strict]["prior_used"]
    if (len(unique_devices) != 16 or len(slots) != 16 or set(counts) != set(plan["release_calibration"])
            or not all(counts.values())):
        raise ValueError("Each of the four domains must exercise strict four-frame history on real DLC ranks")
    calibration = read(TASK / "evidence/hug-spatial/SCENE-CALIBRATION-v2.json")
    if calibration["plan_sha256"] != digest(FULL_PLAN) or len(calibration["reconstructions"]) != 81:
        raise ValueError("The formal population lost its bound front calibration")
    for scene in calibration["reconstructions"]:
        assert_file(scene["renderer_scene"])
        assert_file(scene["camera_height_asset"])
    result = {
        **gate,
        "datasets": dict(Counter(case["dataset"] for case in cases)),
        "strict_history_frames_by_dataset": dict(counts),
        "max_projection_error_px": max(coverage["projection_error_pixels"] for row in rows
                                       for coverage in row["coverage"].values()),
        "median_rank_latency_ms": {arm: {key: median(row["latency_ms"][arm][key] for row in rows)
                                        for key in rows[0]["latency_ms"][arm]} for arm in arms},
        "frames": {arm: sum(row["coverage"][arm]["frames"] for row in rows) for arm in arms},
        "distinct_accelerators": len(unique_devices),
    }
    if result["max_projection_error_px"] > .005:
        raise ValueError("DLC front projection did not match the renderer")
    write(TASK / ADMISSION, result, immutable=True)
    return result


def submit(waves):
    audit_receipt = TASK / "evidence" / f"{JOB_AUDIT}-submission.json"
    if not audit_receipt.is_file():
        queue_job.submit(JOB_AUDIT, 0, 4, 8, 12, ["python", "-B", "src/spatial_vlm_hug_queue.py", "--summarize-gate"],
                         code=("src/spatial_vlm_hug_queue.py", "configs/hug-spatial/gate-v2.json",
                               "evidence/hug-spatial/SCENE-CALIBRATION-v2.json", *SOURCES),
                         after=(JOB_GATE,), status=(str((GATE/"PASS.json").relative_to(TASK)),))
    results = [JOB_AUDIT]
    for wave in waves:
        name = f"c3-1202-hug-spatial-wave-{wave:02d}-v2"
        receipt = TASK / "evidence" / f"{name}-submission.json"
        if not receipt.exists():
            queue_job.submit(name, 16, 62, 370, 13,
                             ["/bin/bash", "src/spatial_vlm_hug_run.sh", "launch",
                              "--plan", FULL_PLAN, "--output", OUTPUT, "--world", "16", "--wave", str(wave)],
                             code=SOURCES, after=(JOB_AUDIT,), status=(ADMISSION,))
        entry = read(receipt)
        if entry["id"] != name or entry["after"] != [JOB_AUDIT]:
            raise ValueError(f"Queue receipt does not identify the bound wave {name}")
        results.append(name)
    return results


def submit_verifier():
    names = [f"c3-1202-hug-spatial-wave-{i:02d}-v2" for i in range(1, 29)]
    if not all((TASK/"evidence"/f"{name}-submission.json").exists() for name in names):
        raise ValueError("All wave identities must be submitted before final blind verification")
    if not (TASK/"evidence"/f"{JOB_COVERAGE}-submission.json").exists():
        queue_job.submit(JOB_COVERAGE, 0, 16, 28, 13,
                         ["python", "-B", "src/spatial_vlm_hug_release.py", "verify", OUTPUT],
                         code=SOURCES, after=names, status=(ADMISSION,))
    if not (TASK/"evidence"/f"{JOB_REPORT}-submission.json").exists():
        queue_job.submit(JOB_REPORT, 0, 16, 28, 13,
                         ["python", "-B", "src/spatial_vlm_hug_report.py"],
                         code=(*SOURCES, "src/spatial_vlm_hug_report.py"), after=(JOB_COVERAGE,),
                         status=(str((OUTPUT/"COVERAGE.json").relative_to(TASK)),))
    return JOB_COVERAGE, JOB_REPORT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-wave", type=int)
    parser.add_argument("--through-wave", type=int)
    parser.add_argument("--summarize-gate", action="store_true")
    args = parser.parse_args()
    if args.summarize_gate:
        print(summarize_gate())
        raise SystemExit(0)
    if args.from_wave is None or args.through_wave is None or not 1 <= args.from_wave <= args.through_wave <= 28:
        parser.error("Wave bounds must lie within 1–28")
    names = submit(range(args.from_wave, args.through_wave+1))
    if args.through_wave == 28:
        names.extend(submit_verifier())
    print("\n".join(names))
