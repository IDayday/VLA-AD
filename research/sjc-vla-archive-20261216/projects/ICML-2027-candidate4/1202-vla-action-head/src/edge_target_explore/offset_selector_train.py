"""Matched-budget source fitting with correct, wrong-parent, or recorded supervision."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from anchor_explore import TASK, read, unchanged
from bc_expand import atomic_file, bind
from navhard_selector_fit import intervals
from offset_selector_actor import BANK, OffsetSelector, choose

ROOT = TASK / "runtime/edge-target-explore/navhard-offset-supervision"
PLAN = TASK / "research/edge-navhard-offset-command-supervision.md"
PREVIOUS = TASK / "runtime/edge-target-explore/navhard-command-selector/expanded"
COMMITTEE_PROGRAM = TASK / "src/edge_target_explore/navhard_six_drivor_actor.py"
ACTOR = Path(__file__).with_name("offset_selector_actor.py")
ROLES = ("fit", "design", "confirm")
MODES = ("offset-idm", "parent-idm", "recorded")
SEEDS = (271861, 271862, 271863)
SHIFTS = (0., .25, .75, 1.5, 3.)
MARGINS = (0., .25, .75, 1.5)
STEPS = 192
SIDE_BATCH = 24
BASE = 2


def register(stage):
    root = ROOT / stage
    root.mkdir(parents=True, exist_ok=True)
    size = {"first": [512, 256, 256], "expanded": [2048, 512, 512], "smoke": [8, 8, 8]}[stage]
    old = read(PREVIOUS / "frozen.json")
    contract = {
        "stage": stage, "requested_new_true_pairs": dict(zip(ROLES, size, strict=True)),
        "same_observation_banks": list(BANK), "inputs": bind(PREVIOUS / "features.json"),
        "committee": old["frozen_committee"], "committee_program": bind(COMMITTEE_PROGRAM),
        "actor": bind(ACTOR), "fit_program": bind(Path(__file__)), "protocol": bind(PLAN),
        "no_offset_v1": True, "seeds": list(SEEDS), "steps": STEPS, "same_each_side_batch": SIDE_BATCH,
        "modes": list(MODES), "source_shift_thresholds_m": list(SHIFTS), "source_estimated_idm_gains": list(MARGINS),
        "aggregate_source_natural_guard": {"absolute_v1_floor": 94., "max_v1_loss": .55, "max_idm_loss": .35},
        "independent_offset_gain_floor": .25, "lower95_offset_gain_floor": -.35, "matched_parent_point_gain_floor": .15,
        "offset_information_is_supervision_only": True, "no_target_for_fit_or_quota": True,
    }
    unchanged(root / "frozen.json", contract)
    return root, contract


def pack_dataset(root, role):
    manifest = read(root / role / "inputs.json")
    path = TASK / manifest["arrays"]["path"]
    if bind(path) != manifest["arrays"]:
        raise ValueError(f"Changed measured-source arrays in {role}")
    with np.load(path, allow_pickle=False) as f:
        bank = {k: f[k] for k in f.files}
    n, m = len(bank["natural_v1"]), len(bank["moved_idm"])
    for tag, count in (("natural", n), ("moved", m)):
        expected = bank[tag+"_causal"].shape == (count, 216) and bank[tag+"_commands"].shape == (count, 3, 8, 3)
        if not expected or len(np.unique(bank[tag+"_tokens"])) != count or len(bank[tag+"_logs"]) != count:
            raise ValueError(f"Incorrect matched true feature contract for {role}/{tag}")
    if not np.isfinite(bank["moved_idm"]).all() or not np.isfinite(bank["parent_idm"]).all():
        raise ValueError("A moved input cannot substitute missing true or wrong-initialized labels")
    return bank


def relative(value):
    return value[:, :2] - value[:, [BASE]]


def normalization(data):
    x = torch.from_numpy(np.concatenate((data["natural_causal"], data["moved_causal"]), axis=0))
    return x.mean(0), x.std(0, unbiased=False).clamp(min=1e-3)


def normalized(value, mean, scale):
    return ((torch.from_numpy(value) - mean) / scale).clamp(-15, 15)


def training_labels(data, mode, natural_keep):
    if mode == "recorded":
        a = relative(data["natural_v1"][natural_keep])
        b = relative(data["moved_recorded_behavior_gain"])
    else:
        a = relative(data["natural_idm"][natural_keep])
        b = relative(data["moved_idm"] if mode == "offset-idm" else data["parent_idm"])
    return torch.from_numpy(a.astype(np.float32) / 5), torch.from_numpy(b.astype(np.float32) / 5)


def fit_models(data, mode, mean, std, steps):
    keep = np.isfinite(data["natural_idm"]).all(1)
    natural = normalized(data["natural_causal"][keep], mean, std)
    moved = normalized(data["moved_causal"], mean, std)
    nat, mov = training_labels(data, mode, keep)
    shift = torch.from_numpy(np.log1p(data["moved_shift_m"]).astype(np.float32))
    voters = []
    objective = nn.SmoothL1Loss(beta=.5, reduction="none")
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = OffsetSelector()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            a = rng.choice(len(natural), size=SIDE_BATCH, replace=len(natural) < SIDE_BATCH)
            b = rng.choice(len(moved), size=SIDE_BATCH, replace=len(moved) < SIDE_BATCH)
            output = model(torch.cat((natural[a], moved[b])))
            label = torch.cat((nat[a], mov[b]))
            label_shift = torch.cat((torch.zeros(len(a)), shift[b]))
            native_action_loss = objective(output[:, :2], label)
            importance = 1 + 2 * (label.abs().max(1).values >= .4).float()
            loss = (native_action_loss.mean(1) * importance).mean() + .25 * objective(output[:, 2], label_shift).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        voters.append(model.eval().requires_grad_(False))
    return voters


def measurements(data, natural_picks, moved_picks):
    ar = np.arange(len(natural_picks))
    br = np.arange(len(moved_picks))
    fixed_natural = data["natural_v1"][:, BASE]
    actual_natural = data["natural_v1"][ar, natural_picks]
    valid_idm = np.isfinite(data["natural_idm"]).all(1)
    natural_idm = data["natural_idm"][ar, natural_picks]
    moved_idm = data["moved_idm"][br, moved_picks]
    return actual_natural, natural_idm, moved_idm, fixed_natural, valid_idm


def viable(data, natural_picks, moved_picks):
    v1, idm, _, fixed_v1, keep = measurements(data, natural_picks, moved_picks)
    return (float(v1.mean()) >= 94. and float((v1 - fixed_v1).mean()) >= -.55
            and float((idm[keep] - data["natural_idm"][keep, BASE]).mean()) >= -.35)


def counts(picks, commands):
    view = commands[np.arange(len(picks)), picks].view(np.uint32)
    fallback = commands[:, BASE].view(np.uint32)
    return {
        "observations": len(picks), "selected_full_commands": dict(zip(BANK, np.bincount(picks, minlength=3).tolist(), strict=True)),
        "changed_issued_commands": int(np.any(view != fallback, axis=(1, 2)).sum()),
    }


def summary(data, natural_picks, moved_picks):
    a, b, c, _, valid = measurements(data, natural_picks, moved_picks)
    n = data["natural_logs"]
    m = data["moved_logs"]
    paired = {BANK[i]: {
        "natural_v1_difference": intervals(a - data["natural_v1"][:, i], n),
        "natural_IDM_difference": intervals(b[valid] - data["natural_idm"][valid, i], n[valid]),
        "moved_IDM_difference": intervals(c - data["moved_idm"][:, i], m),
    } for i in range(3)}
    return {
        "natural_v1": float(a.mean()), "natural_IDM_noEC": float(b[valid].mean()), "moved_IDM_noEC": float(c.mean()),
        "natural_IDM_missing_all_arms": int((~valid).sum()), "paired_fixed_commands": paired,
        "natural_coverage": counts(natural_picks, data["natural_commands"]), "moved_coverage": counts(moved_picks, data["moved_commands"]),
        "natural_constraints_met": viable(data, natural_picks, moved_picks),
    }


@torch.inference_mode()
def predictions(voters, data, mean, std):
    contexts = (data["natural_causal"], data["moved_causal"])
    return [torch.stack([v(normalized(x, mean, std)) for v in voters]).mean(0).numpy() for x in contexts]


def rule_bank(fixed_only=False):
    for shift in SHIFTS:
        if fixed_only:
            yield {"mode": "fixed-reactive", "estimated_shift_m": shift, "reactive_command": 1}
        else:
            for margin in MARGINS:
                yield {"mode": "learned-gain", "estimated_shift_m": shift, "estimated_idm_gain": margin}
    # Conservative fallback for ranking and full stage decisions.
    yield {"mode": "fallback"}


def calibrate(data, estimates, fixed_only=False):
    candidates = []
    rank = []
    for rule in rule_bank(fixed_only):
        a, b = (choose(x, rule) for x in estimates)
        total = measurements(data, a, b)
        accept = viable(data, a, b)
        row = {
            "rule": rule, "passes_natural": accept, "moved_IDM": float(total[2].mean()), "natural_v1": float(total[0].mean()),
            "natural_switches": int(np.sum(a != BASE)), "offset_switches": int(np.sum(b != BASE)),
        }
        candidates.append(row)
        if accept:
            rank.append((row["moved_IDM"], row["natural_v1"], -row["natural_switches"], -len(candidates), rule))
    return (max(rank)[-1] if rank else None), candidates


def fit(stage):
    torch.set_num_threads(1)
    root, authority = register(stage)
    data = {role: pack_dataset(root, role) for role in ROLES}
    logs = [{str(k) for side in ("natural", "moved") for k in d[side+"_logs"]} for d in data.values()]
    if any(a & b for n, a in enumerate(logs) for b in logs[n+1:]):
        raise ValueError("Fit, calibration and confirmation recordings overlap")
    for role in ROLES:
        n = len(data[role]["moved_idm"])
        if n < .9 * authority["requested_new_true_pairs"][role]:
            raise ValueError("More than 10% of the preregistered shared true source panel is missing")
    train = data["fit"]
    center, scale = normalization(train)
    archive = {}
    all_estimates = {}
    for mode in MODES:
        voters = fit_models(train, mode, center, scale, 2 if stage == "smoke" else STEPS)
        all_estimates[mode] = {role: predictions(voters, d, center, scale) for role, d in data.items()}
        decision, trials = calibrate(data["design"], all_estimates[mode]["design"])
        archive[mode] = {"source_design_attempts": trials, "frozen_rule": decision}
        if decision is None:
            continue
        folder = root / "policies" / mode
        folder.mkdir(parents=True, exist_ok=True)
        weights = []
        for seed, voter in zip(SEEDS, voters, strict=True):
            model_path = folder / f"{seed}.pt"
            atomic_file(model_path, lambda f: torch.save(voter.state_dict(), f))
            weights.append(bind(model_path))
        config = folder / "policy.json"
        unchanged(config, {"bank": list(BANK), "committee": authority["committee"], "committee_program": authority["committee_program"],
                           "models": weights, "features": {"mean": center.tolist(), "std": scale.tolist()},
                           "rule": decision, "selector_actor": bind(ACTOR), "study": bind(root / "frozen.json")})
        archive[mode]["policy"] = bind(config)
        archive[mode]["results"] = {role: summary(d, *(choose(e, decision) for e in all_estimates[mode][role]))
                                        for role, d in data.items()}
    ref = all_estimates["offset-idm"]
    decision, tries = calibrate(data["design"], ref["design"], fixed_only=True)
    archive["fixed-reactive-detector"] = {"source_design_attempts": tries, "frozen_rule": decision}
    if decision is not None:
        archive["fixed-reactive-detector"]["results"] = {
            role: summary(value, *(choose(e, decision) for e in ref[role])) for role, value in data.items()
        }
    design = data["design"]
    fixed = [i for i in range(len(BANK))
             if viable(design, np.full(len(design["natural_v1"]), i), np.full(len(design["moved_idm"]), i))]
    best_fixed = max(fixed, key=lambda i: float(design["moved_idm"][:, i].mean())) if fixed else None
    fixed_summaries = {
        name: {role: summary(value, np.full(len(value["natural_v1"]), i), np.full(len(value["moved_idm"]), i))
               for role, value in data.items()} for i, name in enumerate(BANK)
    }
    eligible = False
    paired = None
    if all(archive[mode]["frozen_rule"] for mode in MODES[:2]):
        c = data["confirm"]
        idx = np.arange(len(c["moved_idm"]))
        true, parent = [choose(all_estimates[k]["confirm"][1], archive[k]["frozen_rule"]) for k in MODES[:2]]
        paired = intervals(c["moved_idm"][idx, true] - c["moved_idm"][idx, parent], c["moved_logs"])
        verified = archive["offset-idm"]["results"]["confirm"]
        benefit = verified["paired_fixed_commands"][BANK[BASE]]["moved_IDM_difference"]
        eligible = (stage != "smoke" and verified["natural_constraints_met"] and benefit["value"] >= .25
                    and benefit["ci95"][0] >= -.35 and paired["value"] >= .15)
    result = {"source": bind(root / "frozen.json"), "measured_input_arrays": {k: bind(root/k/"inputs.json") for k in ROLES},
              "same_seeds_steps_observations": True, "selection_fitted_on_design_only": True, "moved_v1_unavailable": True,
              "fixed": fixed_summaries, "source_design_best_eligible_fixed": None if best_fixed is None else BANK[best_fixed],
              "learned": archive, "true_minus_parent_confirm_moved_IDM": paired, "source_substantive_target_eligible": eligible}
    unchanged(root / "source-accepted.json", result)
    print({k: v.get("frozen_rule") for k, v in archive.items()}, "true minus parent", paired, "eligible", eligible, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "first", "expanded"))
    parser.add_argument("phase", choices=("prepare", "fit"))
    args = parser.parse_args()
    (register if args.phase == "prepare" else fit)(args.stage)
