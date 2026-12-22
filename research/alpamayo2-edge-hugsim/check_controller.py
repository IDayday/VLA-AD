"""Check the two heading conventions against HUGSIM's real iLQR solver."""
import ast
import json
import sys
from pathlib import Path

import numpy as np

from hg_controller_diagnosis import corrected_control


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python check_controller.py PATH_TO_UNMODIFIED_HUGSIM")
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root))
    from sim.ilqr.lqr import plan2control

    # Extract only traj2control to avoid importing the renderer and map libraries.
    src = root / "sim/utils/sim_utils.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    function, = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "traj2control"]
    ns = {"np": np, "plan2control": plan2control}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(src), "exec"), ns)
    reference = json.loads(Path(__file__).with_name("controller-check.json").read_text())
    info = {"ego_velo": 1., "ego_steer": 0.}
    for case in reference["rows"]:
        forward = np.arange(1, 9) * 0.5
        plan = np.column_stack((case["curvature"] * forward**2, forward))
        strict = ns["traj2control"](plan, info)
        corrected = corrected_control(plan, info)
        print(case["curvature"], "strict", strict, "corrected", corrected)
        np.testing.assert_allclose(strict, case["strict"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(corrected, case["corrected"], atol=1e-6, rtol=0)


if __name__ == "__main__":
    main()
