"""Prepare S0-only training views and check exact reuse for the spherical reference."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frozen/workflow_v1"))
from b21_common_v1 import B22, NV, W, read, ref, save, sha, stamp

SEEDS = [20261026, 20261027, 20261028]
CONFIG_B22 = B22 / "configs/REPAIR_S0_V1.json"
REFERENCE = W / "1106-il_v2_k32_cross_benchmark_evaluation"


def verified(record):
    path = Path(record["path"])
    assert path.is_file() and sha(path) == record["sha256"], record
    return path


def check_reusable_A(cfg, historic, fixed, teacher, destination):
    new = np.load(read(cfg["behavior_teacher"])["teacher_final"]["path"])
    old_manifest = read(historic["behavior_teacher"])
    old = np.load(verified(old_manifest["teacher_final"]))
    assert historic["K"] == cfg["K"] and historic["seed"] == cfg["seed"]
    for key in ("course", "teacher_count", "global_batch", "native_head_source",
                "learning_rate", "epochs", "reset_optimizer_at"):
        assert historic[key] == cfg[key], key
    assert historic.get("delta_multiplier", 1.) == 1.
    assert np.array_equal(old["indices"], new["indices"])
    assert np.array_equal(old["final_states"], new["final_states"])
    # Match all historical entries to the regenerated scene-independent edit,
    # retaining the same slot order including the identity candidate.
    old_delta = np.load(historic["delta_path"], mmap_mode="r")
    for left in range(0, len(old_delta), 4096):
        assert np.all(old_delta[left:left + 4096] == fixed[None])
    weights_folder = Path(historic["workflow_root"]) / "runs" / historic["name"] / "formal/epoch4"
    proof = read(weights_folder / "COMPLETE.json")
    assert proof["epoch"] == 4 and proof["calls"] == 3 and proof["exposed"] == 32768
    assert not proof.get("engineering_only", False)
    verified(proof["weights"])
    save(destination, dict(status="PASS_B23_HISTORICAL_A_REUSE", weights=proof["weights"],
                           source_epoch=ref(weights_folder / "COMPLETE.json"), teacher=ref(teacher),
                           input_conditions=ref(historic["driver_conditions"]), fixed_delta_exact=True,
                           new_teacher_exact_entire_32768=True, original_measured_cost_not_rebooked=True))
    cfg["driver_conditions"] = historic["driver_conditions"]
    cfg["reused_A"] = str(destination)


def prepare(bank_path, output):
    bank = read(bank_path)
    bank_name = bank["name"]
    original = read(CONFIG_B22)
    all_meta = read(NV / "resources/DATA.json")
    n = len(all_meta["rows"])
    train = np.array(all_meta["indices"]["TRAIN"], np.int64)
    test = np.array(all_meta["indices"]["TEST"], np.int64)
    output.mkdir(parents=True, exist_ok=True)
    with np.load(verified(bank["library"])) as library:
        fixed = library["delta"].copy()
    assert fixed.shape == (bank["K"] + 1, 384) and np.all(fixed[0] == 0)
    delta_path = output / "delta.npy"
    if bank["name"] == "spherical_k32":
        prior = read(original["feedback"])
        from_ = read(verified(prior["source_library"]))
        with np.load(verified(from_["artifact"])) as frozen:
            assert np.array_equal(fixed, frozen["delta"])
        assert prior["only_TRAIN"] and prior["noises"] == 1
        assert np.array_equal(train, np.load(prior["indices"]))
        teacher = verified(prior["teacher_final"])
        feedback = Path(original["feedback"])
    else:
        all_feedback = ROOT / "feedback" / bank_name / "merged_v1/COMPLETE.json"
        full = read(all_feedback)
        assert full["bank"] == ref(bank_path) and full["scenes"] == n and full["noises"] == [0]
        teacher = verified(full["teacher_final"])
        arrays = {}
        for key, tail in (("components", (6,)), ("conditional_marginal", ())):
            src = np.load(full["arrays"][key], mmap_mode="r")
            assert src.shape == (n, bank["K"] + 1, 1, *tail)
            path = output / f"TRAIN_{key}.npy"
            np.save(path, src[train])
            arrays[key] = str(path)
        indices = output / "TRAIN_indices.npy"
        np.save(indices, train)
        feedback = output / "TRAIN_FEEDBACK.json"
        save(feedback, dict(status="PASS_B23_TRAIN_ONLY_S0_LABELS", only_TRAIN=True,
                            noises=[0], indices=str(indices), arrays=arrays, source_full=ref(all_feedback),
                            teacher_final=ref(teacher)))
        if "per_scene_delta" in full:
            delta_path = Path(full["per_scene_delta"])
            assert np.load(delta_path, mmap_mode="r").shape == (n, bank["K"] + 1, 384)
    if not delta_path.exists():
        np.save(delta_path, fixed)
    with np.load(teacher) as targets:
        assert targets["final_states"].shape == (32768, bank["K"] + 1, 8, 3)
        assert set(targets["indices"]) <= set(train)
    test_prefix = B22 / "final_TEST/raw_v1/COMPLETE.json"
    data = read(test_prefix)
    mapping = np.load(data["mapping"], mmap_mode="r")
    assert len(test) == data["scenes"] and (mapping[test] >= 0).all()
    emitted = []
    for seed in SEEDS:
        cfg = dict(original)
        name = f"B23_{bank_name}_s{seed}"
        cfg.update(name=name, display_name=name, scientific_batch=23, stage=3, K=bank["K"],
                   workflow_root=str(output / f"s{seed}"), feedback=str(feedback),
                   behavior_teacher=str(feedback), delta_path=str(delta_path), seed=seed,
                   scene_prefix=str(B22 / "shared_prefix/scenes_v1/COMPLETE.json"),
                   test_scene_prefix=str(test_prefix), bank=str(bank_path))
        if bank_name == "spherical_k32" and seed != 20261027:
            historic = read(REFERENCE / "configs" / f"K32_L1_S{seed}.json")
            check_reusable_A(cfg, historic, fixed, teacher, output / f"A_REUSE_S{seed}.json")
        target = output / f"s{seed}.json"
        save(target, cfg)
        emitted.append(ref(target))
    save(output / "COMPLETE.json", dict(status="PASS_B23_WORKFLOW_INPUTS",
                                       time=stamp(), K=bank["K"], bank=ref(bank_path), configs=emitted))
    return emitted


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.bank, a.out)
