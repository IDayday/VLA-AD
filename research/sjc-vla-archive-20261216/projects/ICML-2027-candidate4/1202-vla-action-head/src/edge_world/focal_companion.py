"""Run the exact frozen W4S interface with a single changed physical proposal."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

import numpy as np
import torch

from external_scorer import ExternalScorer, FORMULA, values
from focal_companion_roster import HOME, MODELS, NAMES, OWN, PLAN, TASK, WORLD, bind, checked, freeze, teacher
from export import read, write_arrays, write_json

PROGRAM = Path(__file__).resolve()
ENGINE = HOME / "real-small-gate.json"
MODELS_16 = 16
OLD_NODES = ("dlc1y655hnd6ohva", "dlch36bkb1sl1c3u")
EXPANSION = TASK / "records/dlc-rotation-dec07/admission"


def token_sha(message):
    t = message.detach().cpu().contiguous()
    data = t.view(torch.uint8).numpy()
    return sha256(data.tobytes()).hexdigest()


def whole_manifest():
    frozen = freeze()
    item = read(HOME / "frozen-student-held-banks.json")
    if item["frozen_roster"] != bind(HOME / "frozen.json") or set(item["sources"]) != set(NAMES):
        raise ValueError("Wrong original recorded student banks")
    ready = {"roster": frozen["held_rows"], "frozen_study": bind(HOME / "frozen.json"), "students": item["held_physical_inputs"],
             "student_source": bind(HOME / "frozen-student-held-banks.json"), "program": bind(PROGRAM),
             "original_adapter": bind(Path(__file__).with_name("external_scorer.py")),
             "original_published_weight_identity": bind(teacher.ROOT / "source.json"), "author_formula": FORMULA,
             "context_reused_for_each_single_slot_change": True, "true_native_horizon": 8}
    write_json(HOME / "physical-input-lock.json", ready)
    return ready


def held(ready):
    rows = read(checked(ready["roster"]))
    with np.load(checked(ready["students"]), allow_pickle=False) as f:
        tokens = f["tokens"].tolist()
        bank = {name: f[name] for name in NAMES}
    if tokens != [r["raw"]["token"] for r in rows] or any(p.shape != (len(rows), 64, 8, 3) for p in bank.values()):
        raise ValueError("Frozen held scoring and input geometry do not have the same observation order")
    return rows, bank


@torch.inference_mode()
def direct_observation(scorer, row):
    inp = scorer.sensors(row)
    native = scorer.agent.forward(inp)
    seed = native["proposals"].detach().cpu().numpy()[0]
    raw_scores = torch.stack([native["pred_logit"][k] for k in teacher.KEYS], dim=-1).detach().cpu().numpy()[0]
    if seed.shape != (64, 8, 3) or raw_scores.shape != (64, 6):
        raise ValueError("The native W4S checkpoint must use 64 true eight-point action slots")
    ctx = scorer.context(inp)
    control = scorer.scores(seed[None], ctx).cpu().numpy()[0]
    if not np.array_equal(control, raw_scores):
        raise ValueError("Whole original teacher diagonal differs from its independent author forward")
    identity = {"real_observed_image_tensor": token_sha(inp["image"]),
                "causal_status_tensor": token_sha(inp["ego_status"]),
                "shared_teacher_scene_hidden_tensor": token_sha(ctx[0])}
    return seed, raw_scores, ctx, identity


def score_one(scorer, row, student):
    teacher_plans, teacher_diagonal, ctx, identity = direct_observation(scorer, row["raw"])
    focal = row["focal_slots"]
    n = len(focal)
    levels = np.empty((len(NAMES), n, 2, 2, 64, 6), np.float32)
    student_original = np.empty((len(NAMES), 64, 6), np.float32)
    geometry = np.empty((len(NAMES), n, 3), np.float64)
    for i, name in enumerate(NAMES):
        student_plans = student[name]
        if student_plans.shape != (64, 8, 3) or not np.isfinite(student_plans).all():
            raise ValueError("Expected complete real student physical geometry")
        student_diagonal = scorer.scores(student_plans[None], ctx).cpu().numpy()[0]
        student_original[i] = student_diagonal
        for j, k in enumerate(focal):
            teacher_bank = teacher_plans.copy()
            student_bank = student_plans.copy()
            teacher_bank[k] = student_plans[k]
            student_bank[k] = teacher_plans[k]
            others = np.arange(64) != k
            if (not np.array_equal(teacher_bank[others], teacher_plans[others])
                    or not np.array_equal(student_bank[others], student_plans[others])):
                raise ValueError("An intervention changed one of the other 63 physical appendages")
            levels[i, j, 0, 0] = teacher_diagonal
            levels[i, j, 0, 1] = scorer.scores(teacher_bank[None], ctx).cpu().numpy()[0]
            levels[i, j, 1, 0] = scorer.scores(student_bank[None], ctx).cpu().numpy()[0]
            levels[i, j, 1, 1] = student_diagonal
            diff = student_plans[k].astype(np.float64) - teacher_plans[k].astype(np.float64)
            delta_yaw = np.arctan2(np.sin(diff[:, 2]), np.cos(diff[:, 2]))
            distance = np.linalg.norm(diff[:, :2], axis=1)
            geometry[i, j] = [float(distance.mean()), float(distance[-1]), float(np.abs(delta_yaw).mean())]
            if j == 0:
                # Replay the two unmodified banks through the same public supplied-action interface.
                if not np.array_equal(scorer.scores(teacher_plans[None], ctx).cpu().numpy()[0], levels[i, j, 0, 0]):
                    raise ValueError("The independent teacher diagonal was not exactly re-issued")
                if not np.array_equal(scorer.scores(student_plans[None], ctx).cpu().numpy()[0], levels[i, j, 1, 1]):
                    raise ValueError("The independent student diagonal was not exactly re-issued")
    if not np.isfinite(levels).all():
        raise ValueError("One matched real soft-scoring experiment is nonfinite")
    return teacher_plans, teacher_diagonal, student_original, levels, geometry, identity


def fit_data():
    root = read(checked(freeze()["FIT_engineering"]))
    wanted = [r["raw"]["token"] for r in root]
    teacher_input = WORLD / "priority-fit/teacher.npz"
    receipt = read(teacher_input.parent / "complete.json")
    if teacher.sha(teacher_input) != receipt["teacher_npz_sha256"]:
        raise ValueError("Changed official published-geometry FIT archive")
    with np.load(teacher_input, allow_pickle=False) as f:
        pay = [f["tokens"].tolist().index(key) for key in wanted]
        t, raw = f["proposals"][pay], f["logits"][pay]
    geometry, projected, proof = {}, {}, {}
    for bone, seed in MODELS:
        name = f"{bone}.{seed}"
        root_a = OWN / "fit" / bone / f"winner-{seed}"
        root_b = OWN / "teacher-on-student" / bone / f"winner-{seed}"
        input_actions = root_a / "actions.npz"
        old_scores = root_b / "values.npz"
        a, b = (read(root_path / "complete.json") for root_path in (root_a, root_b))
        if (teacher.sha(input_actions) != a["actions_sha256"] or b["input_actions_sha256"] != a["actions_sha256"]
                or teacher.sha(old_scores) != b["values_sha256"] or b["scoring_horizon"] != 8):
            raise ValueError("Cannot use a non-identical archived FIT student-score diagonal")
        with np.load(input_actions, allow_pickle=False) as f, np.load(old_scores, allow_pickle=False) as s:
            if f["tokens"].tolist() != s["tokens"].tolist():
                raise ValueError("Archived physical student does not align with archived scores")
            pick = [f["tokens"].tolist().index(key) for key in wanted]
            geometry[name], projected[name] = f["poses"][pick], s["values"][pick]
        proof[name] = {"original_geometry": bind(input_actions), "old_soft_scores": bind(old_scores)}
    return root, geometry, projected, t, raw, proof


def smoke():
    scored = whole_manifest()
    records, student, old_normalized, t, native, originals = fit_data()
    rows, ready = held(scored)
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "PPU-ZW810E":
        raise ValueError("Real DSW smoke must use a single physically assigned PPU")
    scorer = ExternalScorer()
    if scorer.model.poses_num != 8:
        raise ValueError("This exact scorer must score real four-second commands without extrapolation")
    controls, extra = [], []
    for i, row in enumerate(records):
        seed, scored_native, raw_student, measured, geometry, identity = score_one(scorer, row, {k: v[i] for k, v in student.items()})
        if not np.array_equal(seed, t[i]) or not np.array_equal(scored_native, native[i]):
            raise ValueError("Whole-bank FIT teacher geometry/logits do not reproduce the historical file")
        for j, key in enumerate(NAMES):
            if not np.array_equal(values(raw_student[j:j + 1])[0], old_normalized[key][i]):
                raise ValueError("Whole-bank FIT student normalized scores changed relative to their stored output")
        controls.append({"token": row["raw"]["token"], "both_historical_diagonals_exact": True, **identity})
    for kind in ("confirm", "development"):
        i = next(index for index, row in enumerate(rows) if row["kind"] == kind)
        row = rows[i]
        _, _, _, matrix, geometry, identity = score_one(scorer, row, {n: bank[i] for n, bank in ready.items()})
        extra.append({"token": row["raw"]["token"], "scope": kind,
                      "off_diagonal_max_abs_logit_vs_unmodified_companion_diagonal": float(np.max(np.abs(matrix[:, :, 0, 1] - matrix[:, :, 0, 0]))),
                      "focal_ADE_m_min": float(geometry[..., 0].min()), **identity})
    write_json(ENGINE, {"scope": "Real DSW 1PPU and original actual FIT scores; independent held mixed-bank smoke",
               "frozen": bind(HOME / "physical-input-lock.json"), "prior_rules": originals, "exact_as_stored": controls,
               "new_actual_held_checks": extra, "engine": bind(PROGRAM), "actual_card": str(torch.cuda.get_device_properties(0).uuid)})
    print(controls, extra, flush=True)


def worker(rank):
    ready = whole_manifest()
    evidence = read(ENGINE)
    if evidence["frozen"] != bind(HOME / "physical-input-lock.json") or evidence["engine"] != bind(PROGRAM):
        raise ValueError("Missing exact same actual DSW replay proof")
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "PPU-ZW810E":
        raise ValueError("Each official rank needs exactly one authorized physical PPU")
    device = str(torch.cuda.get_device_properties(0).uuid)
    rows, bank = held(ready)
    indices = list(range(rank, len(rows), MODELS_16))
    root = HOME / "workers"
    path = root / f"rank-{rank:02d}.npz"
    receipt = root / f"rank-{rank:02d}.json"
    authority = bind(HOME / "physical-input-lock.json")
    if receipt.is_file():
        old = read(receipt)
        if old["authority"] != authority or checked(old["measurements"]) != path:
            raise ValueError("Existing numerical shard is not from this immutable study")
        return
    score = ExternalScorer()
    outputs = [score_one(score, rows[i], {n: plans[i] for n, plans in bank.items()}) for i in indices]
    t, first, last, mixture, geometry = (np.stack([item[j] for item in outputs]) for j in range(5))
    if np.any(~np.isfinite(geometry)):
        raise ValueError("Nonfinite focal geometry")
    tokens = [rows[i]["raw"]["token"] for i in indices]
    write_arrays(path, {"indices": np.array(indices), "tokens": np.array(tokens), "original_teacher_cmd": t,
                 "original_teacher_logits": first, "original_student_logits": last, "cells_logits": mixture, "focal_geometry": geometry})
    write_json(receipt, {"authority": authority, "measurements": bind(path), "physical_device": device,
              "real_features": dict(zip(tokens, [item[5] for item in outputs], strict=True)), "rows": len(indices)})


def bind_node(node):
    if socket.gethostname() != node + "-master-0" or not os.environ.get("COMPUTE_POOL_TASK"):
        raise ValueError("Bind the official stage to its actual public production worker")
    if node not in OLD_NODES:
        new = EXPANSION / node / "admission-ready.json"
        evidence = read(new)
        if evidence["job"] != node or evidence["status"] != "ADMITTED_REAL_16" or teacher.sha(Path(evidence["proof"])) != evidence["probe_sha256"]:
            raise ValueError("An expansion worker needs its own authentic released 16-PPU proof")


def launch(node):
    bind_node(node)
    ready = whole_manifest()
    rows = read(checked(ready["roster"]))
    old = read(ENGINE)
    if old["frozen"] != bind(HOME / "physical-input-lock.json"):
        raise ValueError("No meaningful real DSW exact fit gate")
    folder = HOME / "workers"
    folder.mkdir(parents=True, exist_ok=True)
    clock = monotonic()
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    cpus = sorted(os.sched_getaffinity(0))
    if len(set(devices)) != MODELS_16 or len(cpus) < MODELS_16:
        raise ValueError("The real experiment must have the authorized 16-card physical production configuration")
    with ExitStack() as fs:
        workers = []
        try:
            for rank, dev in enumerate(devices):
                log = fs.enter_context((folder / f"rank-{rank:02d}.log").open("ab"))
                cmd = ["taskset", "-c", ",".join(map(str, cpus[rank::MODELS_16])), sys.executable, "-Bu", str(PROGRAM), "worker", "--rank", str(rank)]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": dev, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
                workers.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in workers):
                if any(p.poll() not in (None, 0) for p in workers):
                    raise RuntimeError(f"Actual W4S production rank failed; inspect {folder}")
                sleep(.35)
            if any(p.returncode != 0 for p in workers):
                raise RuntimeError(f"Actual W4S production rank failed; inspect {folder}")
        finally:
            for p in workers:
                if p.poll() is None:
                    p.terminate()
            for p in workers:
                p.wait()
    authorities, cards, all_paths = [], [], []
    for rank in range(MODELS_16):
        p = folder / f"rank-{rank:02d}.json"
        item = read(p)
        authorities.append(bind(p))
        all_paths.append(checked(item["measurements"]))
        cards.append(item["physical_device"])
    if len(set(cards)) != MODELS_16:
        raise ValueError("Formal scoring did not use all intended physical PPUs")
    written = {}
    for artifact in all_paths:
        with np.load(artifact, allow_pickle=False) as f:
            for k in f.files:
                written.setdefault(k, []).append(f[k])
    written = {k: np.concatenate(v) for k, v in written.items()}
    order = np.argsort(written["indices"])
    written = {k: values[order] for k, values in written.items()}
    if (written["tokens"].tolist() != [r["raw"]["token"] for r in rows] or len(written["indices"]) != len(rows)
            or not np.array_equal(written["cells_logits"][:, :, :, 0, 0], np.broadcast_to(written["original_teacher_logits"][:, None, None],
                                                                        written["cells_logits"][:, :, :, 0, 0].shape))
            or not np.array_equal(written["cells_logits"][:, :, :, 1, 1], np.broadcast_to(written["original_student_logits"][:, :, None],
                                                                        written["cells_logits"][:, :, :, 1, 1].shape))):
        raise ValueError("The two physical diagonals do not align with their archived unmodified original banks")
    result = HOME / "four-cells.npz"
    write_arrays(result, written)
    write_json(HOME / "actual-complete.json", {"whole_physical_cells": bind(result), "frozen_inputs": bind(HOME / "physical-input-lock.json"),
              "DSW": bind(ENGINE), "six_logits": teacher.KEYS, "cohorts": {"confirm": 92, "development": 128}, "device_order": cards,
              "shards": authorities, "both_complete_original_diagonals_exact": True, "elapsed_s": monotonic() - clock})
    print(len(rows), len(cards), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("smoke", "worker", "launch"))
    p.add_argument("--node")
    p.add_argument("--rank", type=int)
    args = p.parse_args()
    {"smoke": lambda: smoke(), "worker": lambda: worker(args.rank), "launch": lambda: launch(args.node)}[args.action]()
