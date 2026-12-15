"""Read identical official observations and intervene only on support before the frozen fine layer."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np

import credit_inertia as inertia
from credit_inertia_agentinput import COMMAND_GRID_SECONDS, OVERLAP_STEPS, model_inputs, tracker_state
from credit_inertia_agentinput_export import BASE as STANDARD, contract, load_arrays, load_request, pack, requests
from tracking_geometry import activate_runtime
from zero_hug_protocol import local


TASK = inertia.TASK
OUT = TASK / "cache/memory-proposal-screen-v1"
PROTOCOL = TASK / "notes/memory-proposal-screen-contract.md"
PROTOCOL_SHA256 = "dfda09d76de92376d9bf333bfceca954b5147998d1110f5b11dee21af9ce2bc1"
SIZES = {"TRAIN-fixture": 4, "TRAIN-audit": 128, "TUNE-dev": 1577}
METHODS = ("post-static", "early-ec", "compatibility-quota", "motion-overlap", "wide-fine")
BETAS = (.005, .01)
K = 64
M = 192


def identity(scope):
    if inertia.identity(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("Changed screening protocol")
    return {**contract(scope), "screen_protocol_sha256": PROTOCOL_SHA256, "methods": list(METHODS),
            "betas": list(BETAS), "fine_cardinality": [K, K, K, K, M]}


def filled(prefix, ordered, width):
    selected = list(dict.fromkeys([*map(int, prefix), *map(int, ordered)]))[:width]
    if len(selected) != width:
        raise ValueError("Candidate order could not fill its quota")
    return np.array(selected, dtype=np.int64)


def order(scores, ids):
    return ids[np.lexsort((ids, -scores[ids]))]


def tracked_geometry(tracker, local_states, menu, previous, audit):
    now = tracker.run(tracker_state(local_states[-1]), tracker.vocabulary[menu])
    if previous < 0:
        return np.ones(len(menu), dtype=bool), np.zeros(len(menu))
    old = tracker.run(tracker_state(local_states[-2], prior=True), tracker.vocabulary[previous:previous+1])
    mask = tracker.comfort_matrix(old, now, OVERLAP_STEPS)[0]
    a, b = old[:, OVERLAP_STEPS:], now[:, :-OVERLAP_STEPS]
    if audit:
        clock = np.arange(b.shape[1])*COMMAND_GRID_SECONDS
        np.testing.assert_array_equal(mask, tracker.comfort.ego_is_two_frame_extended_comfort(
            np.repeat(a, len(menu), axis=0), b, clock))
    rms = np.sqrt(np.mean(np.square(a[..., :2] - b[..., :2]).sum(axis=-1), axis=-1))
    return mask, rms


def batch_fine(model, contexts, state, ids, prior, call_widths):
    import torch

    score = []
    for head, (slots, summary, coarse) in zip(model.heads, contexts, strict=True):
        widths = []

        def observe_width(_module, inputs):
            widths.append(inputs[0].shape[1])

        hook = head.fine.register_forward_pre_hook(observe_width)
        try:
            refined = head.fine_scores(slots, summary, state, ids).float().sigmoid()
        finally:
            hook.remove()
        if widths != [ids.shape[1]]:
            raise ValueError("The spatial fine layer read a different width from the budget")
        call_widths[widths[0]] += 1
        cheap = coarse[:, :, 1:].float().sigmoid().mean(-1).gather(1, ids)
        score.append(.75 * refined[:, :, 8:].mean(-1) + .25 * cheap)
    return torch.stack(score).mean(0) + model.prior * prior.gather(1, ids)


def batched_decisions(model, state, frame, local_states, before, tracker, audit):
    import torch
    from torch.nn import functional as F
    from policy_credit_features import encode
    from credit_inertia_agentinput import candidate_compatibility

    device = state.device
    head = model.heads[0]
    contexts = [h.scene(frame, state) for h in model.heads]
    cheap = torch.stack([h.coarse_value(ctx[-1], model.prior)
                         for h, ctx in zip(model.heads, contexts, strict=True)]).mean(0)
    prior = torch.stack([F.log_softmax(x[-1][:, :, 0].float(), dim=-1) for x in contexts]).mean(0)
    old = head.shortlist(cheap, state, K).cpu().numpy()
    expanded = head.shortlist(cheap, state, M).cpu().numpy()
    raw = cheap.cpu().numpy()
    universe = np.arange(raw.shape[1])
    if raw.shape != (len(state), 8192) or any(len(np.unique(row)) != K for row in old):
        raise ValueError("Original head does not produce the original unique K64")
    pool = np.stack([filled(base, np.r_[extra, order(row, universe)], M)
                     for base, extra, row in zip(old, expanded, raw, strict=True)])
    if not np.array_equal(pool[:, :K], old):
        raise ValueError("Expansion changed the original menu")
    tracked = [tracked_geometry(tracker, loc, ids, int(previous), audit)
               for loc, ids, previous in zip(local_states, pool, before, strict=True)]
    mask, motion = (np.stack(x) for x in zip(*tracked, strict=True))
    static = []
    quota, near = [], []
    for i, (ids, base, compatible, rms) in enumerate(zip(pool, old, mask, motion, strict=True)):
        static.append(base)
        coarse_order = order(raw[i], ids)
        if before[i] < 0:
            quota.append(base)
            near.append(base)
            continue
        passed = set(ids[compatible].tolist())
        yes = [k for k in coarse_order if k in passed][:K//2]
        no = [k for k in coarse_order if k not in passed][:K//2]
        quota.append(filled(np.r_[yes, no], coarse_order, K))
        near_order = ids[np.lexsort((ids, -raw[i, ids], rms))]
        near.append(filled(base[:K//2], near_order, K))
    static, quota, near = map(np.stack, (static, quota, near))
    calls = Counter()

    def fine(ids):
        tensor = torch.as_tensor(ids, device=device)
        return batch_fine(model, contexts, state, tensor, prior, calls).cpu().numpy()

    static_values, quota_values, near_values, wide_values = [fine(ids) for ids in (static, quota, near, pool)]
    selected = np.empty((len(state), len(BETAS), len(METHODS)), dtype=np.int16)
    specific_menus = np.full((*selected.shape, M), -1, dtype=np.int16)
    mapping = [{k: j for j, k in enumerate(row)} for row in pool]
    if audit:
        witness_ids, witness_values, _, witness_decision = encode(model, frame, state)
        np.testing.assert_array_equal(witness_ids.cpu(), old)
        np.testing.assert_array_equal(witness_values.cpu(), static_values)
        np.testing.assert_array_equal(witness_decision.cpu(), old[np.arange(len(old)), static_values.argmax(1)])
        for i in range(len(state)):
            standard, valid = candidate_compatibility(tracker, local_states[i], old[i], int(before[i]))
            np.testing.assert_array_equal(standard, mask[i, :K])
            if valid != (before[i] >= 0):
                raise ValueError("Standard API predecessor availability differs")

    for b, beta in enumerate(BETAS):
        penalty = beta * inertia.BAD_EC_LOG
        adjusted = torch.full_like(cheap, -float("inf"))
        pool_tensor = torch.as_tensor(pool, device=device)
        modified = cheap.gather(1, pool_tensor) + torch.as_tensor(penalty * ~mask, device=device, dtype=cheap.dtype)
        adjusted.scatter_(1, pool_tensor, modified)
        preferred = head.shortlist(adjusted, state, K).cpu().numpy()
        early = np.stack([
            old[i] if before[i] < 0 else filled([x for x in preferred[i] if x in mapping[i]],
                                                order(adjusted[i].cpu().numpy(), pool[i]), K)
            for i in range(len(state))])
        early_values = fine(early)
        for m, (menu, value) in enumerate(zip((static, early, quota, near, pool),
                                              (static_values, early_values, quota_values, near_values, wide_values),
                                              strict=True)):
            candidates = np.stack([[mapping[i][k] for k in row] for i, row in enumerate(menu)])
            same = np.take_along_axis(mask, candidates, axis=1)
            choice = np.argmax(value.astype(np.float64) + penalty * ~same, axis=1)
            specific_menus[:, b, m, :menu.shape[1]] = menu
            selected[:, b, m] = menu[np.arange(len(menu)), choice]
    if calls != Counter({K: 5*len(model.heads), M: len(model.heads)}):
        raise ValueError(f"Measured fine-layer calls differ from the specified budget: {calls}")
    return {"pool":pool.astype(np.int16), "compatible":mask, "motion_distance":motion.astype(np.float32),
            "menus":specific_menus, "selected":selected, "base":old[np.arange(len(old)), static_values.argmax(1)],
            "static_scores":static_values, "prior_id":before}, dict(calls)


def run_worker(scope, root, rank, world):
    sys.path.insert(0, str(TASK / "cache/vlm-deps"))
    import torch
    from spatial_vlm import SpatialEncoder
    from spatial_vlm_formal import FrozenSpatialPolicy
    from spatial_vlm_head import SpatialFrame
    from vlm_prefix import ReCogDrivePrefix, configure_runtime

    started = monotonic()
    rank_dir = root / f"rank-{rank:02d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    runtime = rank_dir / "runtime"
    expected = identity(scope)
    activate_runtime("v2.2", runtime / "native")
    configure_runtime(runtime / "encoder")
    inertia.CACHE = runtime / "tracker"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = requests(scope)
    if torch.cuda.device_count() != 1 or len(rows) != SIZES[scope]:
        raise ValueError("Unexpected real device or fixed request population")
    indices = np.array_split(np.arange(len(rows)), world)[rank]
    device = torch.device("cuda:0")
    prefix = ReCogDrivePrefix(str(device))
    spatial = SpatialEncoder(str(device))
    policy = FrozenSpatialPolicy(inertia.read(inertia.PLAN)["model"], device)
    tracker = inertia.Tracker()
    checks, chunks = [], []
    np.testing.assert_array_equal(tracker.vocabulary, policy.commands.cpu().numpy())

    def encode_view(view):
        output = prefix.encode(view.rgb, view.history)
        visual, _ = spatial.encode(view.rgb)
        return output["prefix"], visual, view.calibration, output["aux"]

    def feature_batch(views):
        parts = [torch.as_tensor(np.stack(a), device=device) for a in zip(*views, strict=True)]
        return SpatialFrame(*parts[:3]), parts[3]

    for start in range(0, len(indices), 8):
        ix = indices[start:start+8]
        current, earlier, past_map, local_states = [], [], [], []
        for i in ix:
            typed, _ = load_request(rows[i])
            now, old, loc = model_inputs(typed)
            current.append(encode_view(now))
            local_states.append(loc)
            if old is not None:
                past_map.append(len(current)-1)
                earlier.append(encode_view(old))
        frame, state = feature_batch(current)
        prior_ids = np.full(len(ix), -1, dtype=np.int16)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if earlier:
                prev, menu = policy.decide(*feature_batch(earlier))
                if menu.shape != (len(earlier),K) or not (prev[:,None]==menu).any(dim=1).all():
                    raise ValueError("Earlier policy left the fixed K64")
                prior_ids[past_map] = prev.cpu().numpy()
            one, calls = batched_decisions(policy, state, frame, local_states, prior_ids, tracker, start == 0)
        chunks.append(one)
        checks.append(calls)
    result = {name: np.concatenate([r[name] for r in chunks]) for name in chunks[0]}
    pack(rank_dir / "predictions.npz", token=np.array([rows[i]["token"] for i in indices]), index=indices, **result)
    inertia.publish(rank_dir / "PASS.json", {"status":"PASS", "identity":expected, "indices":indices.tolist(),
                    "predictions_sha256":inertia.identity(rank_dir/"predictions.npz"), "actual_fine_calls":checks,
                    "gpu":torch.cuda.get_device_name(), "wall_seconds":monotonic()-started,
                    "peak_allocated_bytes":torch.cuda.max_memory_allocated()})


def launch(scope, out, world):
    stamp = identity(scope)
    rows = requests(scope)
    slots = os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    if len(slots) != world or len(set(slots)) != world:
        raise ValueError("Expected exactly the visible physical cards in this study")
    if scope == "TUNE-dev":
        previous = inertia.read(OUT/"TRAIN-audit"/"REPORT.json")
        if previous["result"]!="UPGRADE" or previous["screen_protocol_sha256"]!=PROTOCOL_SHA256:
            raise ValueError("TUNE may run only after the fixed TRAIN128 screen passes")
    out.mkdir(parents=True,exist_ok=True)
    started=monotonic()
    tasks=[]
    for rank, slot in enumerate(slots):
        log=(out/f"rank-{rank:02d}.log").open("w")
        cmd=[sys.executable,"-B","-u",__file__,"--scope",scope,"--world",str(world),"--rank",str(rank)]
        tasks.append((subprocess.Popen(cmd,env={**os.environ,"CUDA_VISIBLE_DEVICES":slot},
                                       stdout=log,stderr=subprocess.STDOUT),log))
    failures=[]
    for rank,(proc,log) in enumerate(tasks):
        code=proc.wait()
        log.close()
        if code:
            failures.append((rank,code))
    if failures:
        raise RuntimeError(f"Real proposal-screen ranks failed: {failures}")
    parts, receipts = [], []
    for rank, ix in enumerate(np.array_split(np.arange(len(rows)),world)):
        folder=out/f"rank-{rank:02d}"
        proof=inertia.read(folder/"PASS.json")
        path=folder/"predictions.npz"
        if (proof["status"]!="PASS" or proof["identity"]!=stamp or proof["indices"]!=ix.tolist()
                or proof["predictions_sha256"]!=inertia.identity(path)):
            raise ValueError("Incorrect ranked observation receipt")
        parts.append(load_arrays(path))
        receipts.append(proof)
    merged={key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
    if merged["token"].tolist()!=[r["token"] for r in rows]:
        raise ValueError("Ranked predictions escaped the fixed request population")
    if scope=="TRAIN-fixture":
        base=STANDARD/"TRAIN-fixture"
        reference=load_arrays(base/"current/menu.npz")
        obs=load_arrays(base/"observation/observed.npz")
        np.testing.assert_array_equal(reference["token"],merged["token"])
        np.testing.assert_array_equal(reference["ids"],merged["pool"][:,:K])
        np.testing.assert_array_equal(reference["chosen"],merged["base"])
        np.testing.assert_array_equal(obs["previous_action_id"],merged["prior_id"])
        np.testing.assert_array_equal(reference["base"],merged["static_scores"])
    pack(out/"predictions.npz",**merged)
    inertia.publish(out/"PASS.json",{"status":"PASS","identity":stamp,"rows":len(rows),"world":world,
                    "rank_receipts": [r["wall_seconds"] for r in receipts],
                    "wall_seconds":monotonic()-started,"generator_sha256":inertia.identity(Path(__file__)),
                    "predictions_sha256":inertia.identity(out/"predictions.npz"),"score_files_read":0})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=SIZES,required=True)
    parser.add_argument("--world",type=int,choices=(1,16),required=True)
    parser.add_argument("--rank",type=int)
    args=parser.parse_args()
    if (args.world==1)!=(args.scope=="TRAIN-fixture"):
        parser.error("Use one GPU for the 4-request engineering fixture and 16 GPUs for registered panels")
    out=local(OUT/args.scope)
    if args.rank is None:
        launch(args.scope,out,args.world)
    else:
        run_worker(args.scope,out,args.rank,args.world)
