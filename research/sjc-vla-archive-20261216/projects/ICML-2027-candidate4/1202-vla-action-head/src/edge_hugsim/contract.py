"""The G2 HUGSIM controller, scenario, seeds and training-freeze binding."""

import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from transfer_contract import ALPA_SIM_CODE, FROZEN, POPULATION, audit_assets, file_ref


TASK = HERE.parents[1]
OUT = TASK / "runtime/edge-hugsim"
EDGE = HERE.parent / "edge_backbone"
STUDENTS = HERE.parent / "edge_student"
ALPA = TASK.parents[1] / "Alpamayo/1127-batch4-edge-navsim-posttraining"
EARLY = ALPA / "selection/early_test"
SFT_PYTHON = ALPA / "work/ppu-venv/bin/python"
REFERENCE = TASK / "runtime/edge-full-controls"
FULL_FREEZE = REFERENCE / "native-v1/confirmation-lock.json"
G2_WEIGHTS = REFERENCE / "trained-v1/sft-g2"
SMOKE = "kitti360/scene-10320_10520-easy-00"
SEED = 20261122
ROLE_SEED = 270991
CONTROLLER = "strict_upstream"
G2 = "sft-g2"
NON_BC = ("drivor-v1", "static-components", "static-total")
STATIC = NON_BC[1:]


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def model_entry(root, method, engineering):
    folder = root / f"{method}-{ROLE_SEED}"
    proof = read(folder / "complete.json")
    weights = folder / "weights.pt"
    expected = "FIT_ONLY_WEIGHTS_FROZEN" if engineering else "FULL_A_WEIGHTS_FROZEN"
    if (proof["status"] != expected or proof["identity"]["method"] != method
            or proof["identity"]["seed"] != ROLE_SEED or proof["weights_sha256"] != sha(weights)):
        raise ValueError(f"Unexpected frozen G2 head {folder}")
    return {"kind": "static" if method in STATIC else "direct", "method": method,
            "weights": str(weights), "weights_sha256": proof["weights_sha256"], "receipt_sha256": sha(folder / "complete.json")}


def models(engineering):
    if engineering:
        root = TASK / "runtime/edge_student/grid-v1/sft-g2"
        return {"expert": {"kind": "expert"}, "bc": model_entry(root, "bc", True),
                "static": model_entry(root, "static-total", True)}, None
    lock = read(FULL_FREEZE)
    if lock["status"] != "FULL_DESIGN_FROZEN_FOR_CONFIRMATION" or lock["grids_sha256"][G2] != sha(G2_WEIGHTS / "complete.json"):
        raise ValueError("Formal HUGSIM needs the frozen full G2 DESIGN result")
    scores = {method: score for bone, method, score in lock["grid_design_means"] if bone == G2}
    method = max(NON_BC, key=scores.__getitem__)
    return {"expert": {"kind": "expert"}, "bc": model_entry(G2_WEIGHTS, "bc", False),
            "main": model_entry(G2_WEIGHTS, method, False)}, sha(FULL_FREEZE)


def protocol(engineering):
    entries = read(POPULATION)
    if len(entries) != 436 or len({row["reconstruction"] for row in entries}) != 81:
        raise ValueError("Expected the frozen HUGSIM population")
    sources = [HERE / name for name in ("actor.py", "contract.py", "run.py")]
    sources += [EDGE / name for name in ("model.py", "sft.py", "sft_contract.py")]
    sources += [ALPA_SIM_CODE / "simulator.py", EARLY / "hugsim_actor.py", EARLY / "hugsim_idm_limit.py",
                FROZEN / "hg_observations.py", STUDENTS / "model.py", HERE.parent / "features_online.py"]
    variants, lock = models(engineering)
    return {"engineering": engineering, "num_scenarios": 1 if engineering else 436,
            "population_sha256": sha(POPULATION), "controller": CONTROLLER, "simulator_rate_hz": 4,
            "planner_horizon_s": 4, "planner_interval_s": .5, "S0_seed": SEED, "g2_head_seed": ROLE_SEED,
            "models": variants, "full_design_freeze_sha256": lock, "asset_audit": audit_assets(),
            "sources": [file_ref(path) for path in sources]}
