"""Export source-qualified complete command actors for matched native target validation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from anchor_explore import TASK, read, unchanged
from bc_expand import bind
import navhard_a_search as native
from navhard_selector_actor import paths
from offset_selector_actor import OffsetPolicy, causal_features, choose
from offset_selector_train import ACTOR, ROOT

PROFILES = ("offset-idm", "parent-idm")
WORKERS = 10


def directory(stage):
    return ROOT / stage / "target"


def lock(stage):
    source = ROOT / stage / "source-accepted.json"
    gate = read(source)
    if not gate["source_substantive_target_eligible"]:
        raise ValueError("The independent source stage did not support a formal target trial")
    expansion = None
    if stage == "expanded":
        tail = ROOT / stage / "expanded-confirmation.json"
        if not read(tail)["target_pair_allowed"]:
            raise ValueError("The expanded source gate also requires positive new held offsets")
        expansion = bind(tail)
    identities = {name: gate["learned"][name]["policy"] for name in PROFILES}
    if any(bind(TASK / v["path"]) != v for v in identities.values()):
        raise ValueError("A source-confirmed exact causal actor changed")
    root = directory(stage)
    root.mkdir(parents=True, exist_ok=True)
    unchanged(root / "frozen.json", {"source_native_confirmation":bind(source),
              "source_frozen_actor":bind(ACTOR),"deployment_controls":identities,
              "single_source_admitted_pair":True,"same_shared_raw_command_bank":True,"no_extra_target_threshold_search":True,
              "new_held_source_sensitivity":expansion,
              "old_full_navhard": read(native.LOCK)["old_full_navhard"]})
    return read(root / "frozen.json")


def policies(proof):
    acts = {}
    committee = None
    for name, ident in proof["deployment_controls"].items():
        actor = OffsetPolicy(TASK / ident["path"], committee=committee)
        committee = actor.committee
        acts[name] = actor
    return acts, committee


@torch.inference_mode()
def decode(item):
    stage, role, indices, verify = item
    torch.set_num_threads(1)
    source, _, auxiliary = native.inputs(role)
    proof = read(directory(stage) / "frozen.json")
    actors, committee = policies(proof)
    values = {name: np.empty((len(indices), 8, 3), np.float32) for name in actors}
    assignments = {name: np.empty(len(indices), dtype=np.int64) for name in actors}
    for i in range(0, len(indices), 20):
        ids = indices[i:i+20]
        obs = source.gather(ids)
        state = torch.from_numpy(np.array(auxiliary[ids], copy=True))
        for j in range(len(ids)):
            z, q, h = obs["z"][j:j+1], obs["query"][j:j+1], state[j:j+1]
            bank = paths(committee, z, q, h)
            context = causal_features(z, bank, h)
            for name, actor in actors.items():
                chosen = choose(actor.infer(context), actor.rule)[0]
                sent = bank[0, chosen]
                if verify and i+j < 8 and not np.array_equal(sent.view(np.uint32), actor(z,q,h).numpy()[0].view(np.uint32)):
                    raise ValueError("Shared prediction instrumentation altered the actual online policy")
                values[name][i+j] = sent
                assignments[name][i+j] = chosen
    return indices, values, assignments


def export(stage, scope):
    proof = lock(stage)
    source, tokens, _ = native.inputs(scope)
    folder = directory(stage) / scope
    folder.mkdir(parents=True, exist_ok=True)
    blocks = source.coordinates[:, 0]
    groups = [np.flatnonzero(np.isin(blocks, key)) for key in np.array_split(np.unique(blocks), WORKERS) if len(key)]
    values = {name: np.full((len(tokens), 8, 3), np.nan, np.float32) for name in PROFILES}
    actions = {name: np.full(len(tokens), -1, dtype=np.int64) for name in PROFILES}
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn")) as workers:
        for rows, predictions, assigned in workers.map(decode, [(stage, scope, group, i==0) for i, group in enumerate(groups)]):
            for name in PROFILES:
                values[name][rows] = predictions[name]
                actions[name][rows] = assigned[name]
    old = read(native.ROOT / scope / "exports.json")["unique"][native.LEADER]
    origins = {native.LEADER: old}
    aliases = {native.LEADER: native.LEADER}
    for name in PROFILES:
        data = values[name]
        slots = actions[name]
        if not np.isfinite(data).all() or (slots < 0).any():
            raise ValueError("Actor did not send a real command for every official request")
        same = next((o for o in origins if o in values and np.array_equal(data.view(np.uint32), values[o].view(np.uint32))), None)
        if same is None:
            submission = folder / (name + ".json")
            unchanged(submission, dict(zip(tokens.tolist(), data.tolist(), strict=True)))
            origins[name] = bind(submission)
        aliases[name] = same or name
    unchanged(folder / "exports.json", {
        "cohort": scope, "roles": list(PROFILES), "source_authority": bind(directory(stage)/"frozen.json"),
        "real_causal_feature_plan": source.plan_sha, "rows": len(tokens), "unique": origins, "aliases": aliases,
        "physical_command_selection": {name: np.bincount(a, minlength=3).tolist() for name, a in actions.items()},
        "single_frame_actor_bitwise_checks_per_arm": 8, "scope_not_part_of_causal_input": True
    })


def official(stage, scope=None):
    root = directory(stage)
    with patch.multiple(native, ROOT=root, LOCK=root / "frozen.json"):
        native.report() if scope is None else native.evaluate(scope)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("first", "expanded"))
    p.add_argument("action", choices=("prepare", "export", "score", "report"))
    p.add_argument("--scope", choices=("TEST", "NAVHARD"))
    a = p.parse_args()
    if a.action in ("export", "score"):
        (export if a.action == "export" else official)(a.stage,a.scope)
    else:
        (lock if a.action == "prepare" else official)(a.stage)
