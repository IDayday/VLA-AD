"""Generate paired NAVTEST inputs, replay their menu and obtain official v1.1 PDMS."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from motion_anchored_menu import retime
from motion_observed import plan_summary, project_vla
from navsim_motion_inputs import MANIFEST_SHA, OUTPUT, VARIANTS, cases, qwen_scenes, target
from qwen_cohort import PILOT, digest, read, write_local
from qwen_runtime import PreparedScene, QwenPilot, V1Scorer, identity, input_signature, torch
from world_pair_physics import controls_for_native, rollout_ego


def action(row, plan):
    p = np.asarray(plan, dtype=np.float32)
    if p.shape != (50, 3) or not np.isfinite(p).all():
        raise ValueError("Expected 50 finite native Qwen poses")
    return {**row, "native_trajectory": p.tolist(), "submitted_trajectory": p[4:40:5].tolist()}


def inference(policy, case):
    started = monotonic()
    single, natural, observation = qwen_scenes(case)
    seed = case["action_seeds"][0]
    rows, turns, timing = {}, {}, {}
    hidden = None
    for label, scene in (("current_p", single), ("history_p", natural)):
        t = monotonic()
        inputs = policy.policy.prepare(scene)
        signature = input_signature(inputs)
        prepared = PreparedScene({k: v.to(policy.model.device) if torch.is_tensor(v) else v for k, v in inputs.items()},
                                 observation, signature)
        turn = policy.generate(prepared, locations=((31, "last"),) if label == "history_p" else ())
        if label == "history_p":
            ((layer, index), payload), = turn.vectors.items()
            hidden = payload["h_post_block"].detach().float().cpu().numpy()
            if (layer != 31 or index != turn.receipt["last_valid_token_index"]
                    or hidden.shape != (2560,) or not np.isfinite(hidden).all()):
                raise ValueError("Last-layer action context is invalid")
        rows[label], = policy.plan_batch(prepared, turn, (seed,), head="rl")
        torch.cuda.synchronize()
        turns[label] = turn.receipt
        timing[label] = monotonic() - t
        del turn, prepared, inputs
    if rows["current_p"]["expert_noise_sha256"] != rows["history_p"]["expert_noise_sha256"]:
        raise ValueError("Actual action noise changed across conditions")
    p = rows["current_p"]
    rows["current_retimed"] = action(p, retime(np.asarray(p["native_trajectory"], dtype=np.float32)))
    return {"manifest_sha256": MANIFEST_SHA, "token": case["query"]["token"], "session": case["session"],
            "observation": observation, "actions": rows, "turns": turns, "timing_s": timing,
            "h_post_block_layer31_last_float32": hidden.tolist(), "seconds": monotonic() - started}


def menu_replay(actions, ego):
    initial = np.r_[0.0, 0.0, 0.0, max(0.0, ego[0]), ego[1]]
    tracks = []
    controls = []
    for k in VARIANTS[:2]:
        u = controls_for_native(actions[k]["native_trajectory"], initial, 4.0)
        tracks.append(rollout_ego(initial, u))
        controls.append(u)
    tracks = np.asarray(tracks)
    if tracks.shape != (2, 17, 5) or not np.isfinite(tracks).all():
        raise ValueError("Unexpected HUGSIM feature-replay shape")
    return tracks, np.asarray(controls)


def menu_features(case, prediction, perception):
    ego = np.asarray(perception["ego"])
    tracks, controls = menu_replay(prediction["actions"], ego)
    xy = tracks[:, :, :2]
    current = np.r_[ego, xy[:, [4, 8, 12, 16], :].ravel(), perception["current_detector"]]
    history = np.r_[current, plan_summary(prediction["actions"]["history_p"]),
                    project_vla(np.asarray(prediction["h_post_block_layer31_last_float32"]))]
    if current.shape != (28,) or history.shape != (66,) or not np.isfinite(history).all():
        raise ValueError("Transfer feature shape changed")
    return {"manifest_sha256": MANIFEST_SHA, "token": case["query"]["token"],
            "inference_sha256": digest(target("inference", case)),
            "perception_sha256": digest(target("perception", case)),
            "static": current.tolist(), "temporal": history.tolist(),
            "track_states": tracks.tolist(), "track_controls": controls.tolist()}


def score(case, scorer, prediction):
    start = monotonic()
    rows = scorer.score(case, (prediction["actions"][k] for k in VARIANTS))
    return {"manifest_sha256": MANIFEST_SHA, "inference_sha256": digest(target("inference", case)),
            "token": case["query"]["token"], "seconds": monotonic() - start,
            "official_pdms": dict(zip(VARIANTS, rows, strict=True))}


def parity(case, row):
    i, token = case["index"], case["query"]["token"]
    path = PILOT / "results/qwen-navtest-lockbox/predictions" / f"{i // 16:02d}/{i:03d}-{token}.json"
    if not path.is_file():
        return None
    old = read(path)
    if old["manifest_sha256"] != MANIFEST_SHA or old["case"] != case:
        raise ValueError("Archived input identity changed")
    reference, = [b for b in old["branches"] if b["name"] == "rl_greedy"]
    plan = reference["actions"][0]
    turn = row["turns"]["history_p"]
    current = row["actions"]["history_p"]
    if (plan["action_seed"] != current["action_seed"]
            or plan["expert_noise_sha256"] != current["expert_noise_sha256"]
            or reference["turn"]["processed_input_sha256"] != turn["processed_input_sha256"]):
        raise ValueError("New history inputs or noise differ from the archived natural Qwen inference")
    delta = np.asarray(plan["native_trajectory"]) - np.asarray(current["native_trajectory"])
    return {"old_prediction_sha256": digest(path), "text_ids_match":
            reference["turn"]["generated_token_ids"] == turn["generated_token_ids"],
            "max_xy_m": float(np.linalg.norm(delta[:, :2], axis=-1).max())}


def saved(stage, case):
    path = target(stage, case)
    if not path.is_file():
        return None
    row = read(path)
    if row["manifest_sha256"] != MANIFEST_SHA or row["token"] != case["query"]["token"]:
        raise ValueError(f"Frozen receipt identity changed at {path}")
    return row


@contextmanager
def stage_lock(stage):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / (stage + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(stage, roster, follow=False):
    start = monotonic()
    policy = None
    scorer = None
    if stage == "inference":
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise ValueError("Bind the device authorized for this inference window")
        binding = {"model": identity(), "manifest_sha256": MANIFEST_SHA,
                   "code_sha256": {str(p): digest(p) for p in (Path(__file__),
                       Path(__file__).with_name("navsim_motion_inputs.py"), Path(__file__).with_name("motion_anchored_menu.py"))}}
        path = OUTPUT / "inference-binding.json"
        if path.exists() and read(path) != binding:
            raise ValueError("Frozen inference binding changed")
        write_local(path, binding)
    while True:
        done = 0
        for case in roster:
            output = target(stage, case)
            if saved(stage, case) is None:
                if stage == "inference":
                    if policy is None:
                        policy = QwenPilot("rl")
                    record = inference(policy, case)
                    record["archived_history_inference_parity"] = parity(case, record)
                else:
                    p = saved("inference", case)
                    if p is None:
                        continue
                    if stage == "menu":
                        perception = saved("perception", case)
                        if perception is None:
                            continue
                        record = menu_features(case, p, perception)
                    else:
                        if scorer is None:
                            scorer = V1Scorer()
                        record = score(case, scorer, p)
                write_local(output, record)
                print(stage, case["index"] + 1, len(roster), case["query"]["token"],
                      f"elapsed={monotonic() - start:.2f}s", flush=True)
            done += 1
        if done == len(roster) or not follow:
            print(stage, "coverage", done, len(roster), flush=True)
            return
        sleep(10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("inference", "menu", "official"))
    p.add_argument("--limit", type=int)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    roster = cases()[:args.limit]
    with stage_lock(args.stage):
        run(args.stage, roster, args.follow)


if __name__ == "__main__":
    main()
