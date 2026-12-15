"""Measure corrected source actions in their own true NAVSIM or SimScale cache."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import lzma
import multiprocessing
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

from anchor_explore import read, unchanged
from bc_expand import atomic_file, bind
from human_forward_prefix import HOME, KINDS, LOCK, OFFSET, PANELS, TASK, checked, offset
from human_forward_prefix_actor import CONTROLS, ROLES
from navhard_selector_fit import intervals

METRICS = ("score_no_ec", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
           "time_to_collision_within_bound")
PROGRAM = Path(__file__).resolve()
AUTHORITY = HOME / "source-evidence-rule.json"
ENGINE = None


def freeze_evidence():
    unchanged(AUTHORITY, {"program": bind(PROGRAM), "source": bind(LOCK), "target_gate_applies_to_one_half_candidate": True,
              "independent_B_and_C_concordance": ["more than half of actual source B activations have recorded first x above 2 cm",
                    "mean first-x absolute error decreases for modified B actions", "aggregate native NC and DAC do not decline"],
              "independent_C_minimum_attested_trigger_recordings": 10,
              "native_total_and_per_stratum_kept": True, "only_physically_changed_observations_native_replayed": True,
              "observational_not_causal_in_external_simulators": True})


def start_offset(folder):
    global ENGINE
    with patch.object(offset, "OUT", folder):
        ENGINE = offset.runtime()(2, navhard=True)


def replay_offset(item):
    role, idx, side, token, actions, folder = item
    _, rows = offset.roster(role)
    scene = rows[idx]
    if scene[side]["token"] != token:
        raise ValueError("Shifted SimScale cache does not match this exact camera and source time")
    previous = OFFSET / role / "early" / ("wrong" if side == "clean" else "true") / (scene["moved"]["token"] + ".json")
    if previous.is_file():
        cache = read(previous)["cache_evidence"]
        raw = lzma.decompress(checked(cache["exact_cache"]).read_bytes())
        expected = "ORIGINAL" if side == "clean" else "SYNTHETIC"
        if (cache["source_frame_type"] != expected or cache["real_source_token"] != token
                or cache["absolute_t0_us"] != scene["initial_states"][offset.SCOPES.index(side)]["timestamp"]):
            raise ValueError("Refusing any other starting position or cache time")
    else:
        raw, cache = offset.build(scene, side, ENGINE, folder / "cache")
    observed = {}
    for p in actions.reshape(-1, 8, 3):
        ident = p.tobytes()
        if ident not in observed:
            native = offset.play(raw, p, ENGINE, False, trace=False)
            row = native["native_components"]
            observed[ident] = (native, np.array([native["source_Diagnostic_noEC"], *[row[k] for k in METRICS[1:]]]))
    metric = np.stack([observed[p.tobytes()][1] for p in actions.reshape(-1, 8, 3)]).reshape(*actions.shape[:2], len(METRICS))
    return metric, {"cache": cache["exact_cache"], "native_used_correct_offset_or_clean": side, "current_source_token": token,
                    "native_distinct_commands": len(observed), "native_ego_sequences": [n["actual_ego_states_sha256"] for n, _ in observed.values()]}


def ordinary_replay(folder, tokens, actions):
    sys.path.insert(0, str(TASK / "src"))
    import score_policies as evaluator
    from navhard_six_drivor_source_native import source_one
    from score_navsim import BINDING, load_cohort

    evaluator.initialize(folder, "navhard")
    universe = load_cohort(BINDING.read_bytes(), "TRAIN")
    select = [evaluator.V2_METRICS.index(k) for k in METRICS]
    jobs = [(str(t), universe[t], p.reshape(-1, 8, 3)) for t, p in zip(tokens, actions, strict=True)]
    with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("fork")) as pool:
        rows = list(pool.map(source_one, jobs))
    values = np.stack([r[0][:, select] for r in rows]).reshape(*actions.shape[:3], len(METRICS))
    return values, {str(t): {"ordinary_TRUE_TRAIN_binding": True, "distinct_commands": row[2],
                            "original_recording": jobs[i][1]["log_name"]} for i, (t, row) in enumerate(zip(tokens, rows, strict=True))}


def source(role, kind):
    p = HOME / PANELS[role] / "source-export.json"
    stamp = read(p)
    path = checked(stamp["source_bank"])
    folder = p.parent / kind
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as f:
        region = np.isin(f["strata"], KINDS[:2] if kind == "ordinary" else KINDS[2:])
        chosen = np.flatnonzero(region & np.any(f["gamma"] > 0, axis=(1, 2)))
        tokens = f["tokens"][chosen]
        actions = f["commands"][chosen]
        indices = f["indices"][chosen]
        strata = f["strata"][chosen]
    evidence = {}
    if not len(chosen):
        scores = np.empty((0, len(ROLES), len(CONTROLS), len(METRICS)))
    elif kind == "ordinary":
        scores, evidence = ordinary_replay(folder, tokens, actions)
    else:
        jobs = [(role, index, label.removeprefix("offset-"), key, p, folder)
                for index, label, key, p in zip(indices, strata, tokens, actions, strict=True)]
        with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("fork"),
                                 initializer=start_offset, initargs=(folder,)) as pool:
            output = list(pool.map(replay_offset, jobs))
        scores = np.stack([row[0] for row in output])
        evidence = dict(zip(map(str, tokens), [row[1] for row in output], strict=True))
    if not np.isfinite(scores).all() or len(scores) != len(chosen):
        raise ValueError("The native source replay must score all potentially modified physical commands")
    matrix = folder / "native.npz"
    atomic_file(matrix, lambda f: np.savez(f, source_rows=chosen, tokens=tokens, scores=scores, metrics=METRICS))
    unchanged(folder / "complete.json", {"source_commands": bind(p), "native": bind(matrix), "physical_cases": len(chosen),
              "whole_protocol": "source-native 4-second reactive IDM without cross-frame EC", "matched_cache_proofs": evidence})
    print(role, kind, len(chosen), flush=True)


def statistics(data, gain, selected, role):
    j = tuple(ROLES).index(role)
    token_count = int(selected.sum())
    actual = data["commands"][:, j]
    reference = data["recorded_poses"]
    logs = data["recordings"]
    mask = selected & data["trigger"][:, j]
    x = reference[mask, 0, 0]
    response = {"all_cases": token_count, "all_recordings": len(set(logs[selected])), "triggered": int(mask.sum()),
                "triggered_distinct_recordings": len(set(logs[mask])), "actual_GT_x_first_gt_2cm": int((x > .02).sum()),
                "actual_GT_x_first_lt_minus2cm": int((x < -.02).sum()), "actual_GT_stationary_within_2cm": int((np.abs(x) <= .02).sum()),
                "current_signed_speed_negative": int((data["speed"][selected] < 0.).sum()), "variants": {}}
    for i, name in enumerate(CONTROLS[1:], 1):
        changed = selected & (data["gamma"][:, j, i] > 0.)
        first = np.abs(actual[:, i, 0, 0] - reference[:, 0, 0]) - np.abs(actual[:, 0, 0, 0] - reference[:, 0, 0])
        ade = np.linalg.norm(actual[:, i, :, :2] - reference[:, :, :2], axis=-1).mean(1) - np.linalg.norm(actual[:, 0, :, :2] - reference[:, :, :2], axis=-1).mean(1)
        metrics = gain[:, j, i] * 100
        response["variants"][name] = {"modified": int(changed.sum()), "gamma_clipped_to_one": int((data["gamma"][selected, j, i] == 1).sum()),
            "gt_first_x_absolute_error_delta_m_among_modified": intervals(first[changed], logs[changed]) if changed.any() else None,
            "gt_ADE_delta_m_among_modified": intervals(ade[changed], logs[changed]) if changed.any() else None,
            "native_difference_pp_among_modified": {k: intervals(metrics[changed, c], logs[changed]) for c, k in enumerate(METRICS)} if changed.any() else None,
            "native_difference_pp_among_all_in_stratum": {k: intervals(metrics[selected, c], logs[selected]) for c, k in enumerate(METRICS)}}
    return response


def summary():
    checked(read(AUTHORITY)["program"])
    results, stamps, gate = {}, {}, {}
    for label in PANELS.values():
        p = HOME / label / "source-export.json"
        bank = checked(read(p)["source_bank"])
        with np.load(bank, allow_pickle=False) as f:
            case = {k: f[k] for k in f.files}
        gain = np.zeros((len(case["tokens"]), len(ROLES), len(CONTROLS), len(METRICS)), np.float64)
        found = []
        stamps[label] = {"export": bind(p)}
        for kind in ("ordinary", "offset"):
            q = HOME / label / kind / "complete.json"
            proof = read(q)
            stamps[label][kind] = bind(q)
            if proof["source_commands"] != bind(p):
                raise ValueError("Native replay and current causal source commands disagree")
            with np.load(checked(proof["native"]), allow_pickle=False) as f:
                i = f["source_rows"]
                scores = f["scores"]
                if not np.array_equal(f["tokens"], case["tokens"][i]) or f["metrics"].tolist() != list(METRICS):
                    raise ValueError("Native scores lost row, state or metric order")
                gain[i] = scores - scores[:, :, :1]
                found.extend(i.tolist())
        correct = np.flatnonzero(np.any(case["gamma"] > 0, axis=(1, 2))).tolist()
        if sorted(found) != correct:
            raise ValueError("At least one potentially changed physical source observation was omitted")
        results[label] = {kind: {role: statistics(case, gain, case["strata"] == kind, role) for role in ROLES} for kind in KINDS}
        b = statistics(case, gain, np.ones(len(case["tokens"]), dtype=bool), "B")
        candidate = b["variants"]["half"]
        safety = candidate["native_difference_pp_among_all_in_stratum"]
        physical = candidate["gt_first_x_absolute_error_delta_m_among_modified"]
        gate[label] = {"sufficient_C_distinct_trigger_logs_if_required": label != "C" or b["triggered_distinct_recordings"] >= 10,
                       "true_forward_majority": b["actual_GT_x_first_gt_2cm"] * 2 > b["triggered"],
                       "first_x_absolute_error_reduced": bool(physical and physical["value"] < 0.),
                       "native_NC_and_DAC_no_mean_drop": all(safety[k]["value"] >= 0. for k in METRICS[1:3]),
                       "triggered": b["triggered"], "triggered_recordings": b["triggered_distinct_recordings"]}
    admissions = all(gate[label][k] for label in gate for k in ("sufficient_C_distinct_trigger_logs_if_required",
                     "true_forward_majority", "first_x_absolute_error_reduced", "native_NC_and_DAC_no_mean_drop"))
    unchanged(HOME / "source-accepted.json", {"source_rule": bind(AUTHORITY), "receipts": stamps, "for_each_separate_stratum": results,
              "diagnostic_gates_B_and_C": gate, "source_supports_tests": admissions,
              "combined_gate_uses_the_enriched_observation_mixture_only_as_a_diagnostic": True})
    print("source support", admissions, gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "ordinary", "offset", "summary"))
    parser.add_argument("--role", choices=tuple(PANELS))
    args = parser.parse_args()
    if args.step in ("ordinary", "offset"):
        source(args.role, args.step)
    else:
        {"freeze": freeze_evidence, "summary": summary}[args.step]()
