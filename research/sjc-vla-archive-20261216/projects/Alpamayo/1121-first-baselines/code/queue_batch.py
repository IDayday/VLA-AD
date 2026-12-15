"""Submit a frozen 16-PPU batch through the public compute pool."""

import argparse
import json
import subprocess
from pathlib import Path

from campaign import PROJECT, TASK, inventories


GROUP = "alpamayo-1121-eval"
NODE_GATE = "/dev/shm/alpamayo-1121-pool-eligible"
POOL = PROJECT.parent / "compute-pool/bin/pool"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", help="A compute-pool task ID")
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("smoke", "formal"), required=True)
    parser.add_argument("--cpus", type=int, default=128)
    parser.add_argument("--mem-gb", type=int, default=512)
    parser.add_argument("--accepted", type=Path, help="A successful real 16-device acceptance record for this model")
    args = parser.parse_args()
    plan_path = args.plan.resolve(strict=True)
    output = args.output.resolve()
    if not plan_path.is_relative_to(TASK / "work") or not output.is_relative_to(TASK / "work") or output.exists():
        parser.error("Use a staged plan and a new output directory under the campaign work directory")
    plan = json.loads(plan_path.read_text())
    if plan["ranks"] != 16 or "smoke_steps" in plan:
        parser.error("This DLC entry requires 16 devices and the full rollout horizon")

    code = TASK / "code"
    single = plan.get("policy_variant") == "edge-single"
    native = PROJECT / "config/nurec-ppu"
    tracked = [plan_path, code / "campaign.py", code / "run_batch.py", native / "native_services.py", PROJECT / "env.sh",
               PROJECT / "bin/nurec-ppu", PROJECT / "bin/alpasim-driver-ppu",
               PROJECT / "public/nurec-26.10/nurec/libs/slang_gaussians/collector/collector.py"]
    if plan["model"] == "1.5":
        tracked.append(PROJECT / "bin/with-team-weights-readonly")
    if plan["model"].startswith("recog-"):
        tracked.extend([code / "run_recog_driver.sh", *sorted((TASK / "recogdrive").rglob("*.py"))])
    if plan["model"] == "edge":
        tracked.extend([
            PROJECT / "public/tools/alpamayo2-edge/src/alpamayo2_edge/helper.py",
            PROJECT / "public/envs/alpamayo-drivers-ppu22/lib/python3.12/site-packages/alpasim_driver/models/alpamayo2_edge_model.py",
        ])
    if plan.get("edge_empty_geometry_nav"):
        if (plan["model"], plan["navigation"]) != ("edge", "geometry"):
            parser.error("Empty geometry navigation fallback is restricted to Edge geometry")
        tracked.append(native / "edge_empty_geometry_nav.py")
    command = [POOL, "submit", "--id", args.job_id, "--group",
               "alpamayo-1121-edge-single" if single else GROUP, "--gpus", "16",
               "--cpus", str(args.cpus), "--mem-gb", str(args.mem_gb),
               "--priority", "0" if args.phase == "smoke" else "10",
               "--require-path", NODE_GATE, "--stall-seconds", "2400"]
    if args.phase == "formal":
        _, filtered = inventories()
        if any((clip in filtered) != (plan["navigation"] == "recorded") for clip in plan["scenes"]):
            parser.error("Formal navigation uses V5 on eval875 and geometry on the remaining 38 scenes")
        if not args.accepted:
            parser.error("Formal work requires a real 16-device acceptance record")
        accepted = json.loads(args.accepted.read_text())
        if accepted.get("status") != "accepted" or accepted.get("model") != plan["model"]:
            parser.error("The acceptance record must match the model and have status accepted")
        if accepted.get("policy_variant") != plan.get("policy_variant"):
            parser.error("The acceptance record must match the policy variant")
        if single and accepted.get("navigation") != plan["navigation"]:
            parser.error("Edge single-candidate formal work requires its own navigation acceptance")
        execution = accepted.get("execution", {})
        if not execution.get("pool_task") or len(accepted.get("devices", {})) != 16:
            parser.error("The acceptance record must come from a 16-device compute-pool run")
        command.extend(["--require-status", f"{args.accepted.resolve()}=accepted"])
    entrypoint = code / "run_dlc_batch.sh"
    if single and args.phase == "smoke":
        tracked.extend(code / name for name in ("edge_single.py", "verify_batch.py",
                                                "aggregate_campaign.py", "run_dlc_batch.sh"))
        entrypoint = code / "run_edge_single_gate.sh"
    for path in tracked:
        command.extend(["--code", path])
    command.extend(["--", "/bin/bash", entrypoint, plan_path, output])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
