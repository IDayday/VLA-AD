"""Verify the small matched A/F gate and record stage-specific proof."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "frozen/workflow_v1"
sys.path.insert(0, str(KERNELS))
from b21_common_v1 import read, ref, save, stamp


def main(a):
    cfg = read(a.config)
    root = Path(cfg["workflow_root"])
    scope = "DSW" if a.dsw else "real16"
    if not a.dsw:
        for script in ("b21_A_job_v3.py", "b21_F_job_v2.py"):
            subprocess.run([sys.executable, "-u", "-B", str(KERNELS / script), "--config", str(a.config),
                            "--scope", scope, "--steps", "1"], check=True)
    expected = 1 if a.dsw else 16
    path_a = root / "runs" / cfg["name"] / scope
    path_f = root / "scorers" / cfg["name"] / scope
    traces = []
    for folder, updates, parameters, epochs in (
        (path_a, 4, 33742467, [1, 2, 3, 4]),
        (path_f, 4, 5800966, [0, 1, 2, 3, 4]),
    ):
        costs = [read(folder / f"rank{i:02d}_COST.json") for i in range(expected)]
        assert all(c["actual_optimizer_updates"] == updates and c["updated_parameters"] == parameters and c["engineering_only"] for c in costs)
        assert all(len({read(folder / f"epoch{e}/rank{i:02d}_FINAL.json")["weights_sha256"]
                        for i in range(expected)}) == 1 for e in epochs)
        traces.append(dict(folder=str(folder), parameter_count=parameters, epochs=epochs,
                           rank_costs=[ref(folder / f"rank{i:02d}_COST.json") for i in range(expected)]))
    save(root / f"{scope}_ACCEPTANCE.json", dict(status="PASS_B23_DSW_WORKFLOW" if a.dsw else "PASS_B23_REAL16_WORKFLOW",
         time=stamp(), devices=expected, config=ref(a.config), records=traces))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("--dsw", action="store_true")
    main(p.parse_args())
