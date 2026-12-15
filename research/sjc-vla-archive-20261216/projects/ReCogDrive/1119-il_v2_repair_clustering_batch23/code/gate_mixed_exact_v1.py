"""Generate one common-noise IL trajectory and official score per candidate."""
import argparse
import concurrent.futures
import tempfile
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
B13 = WORK / "1102-repair_framework_consolidation_batch13"
B16 = WORK / "1106-il_v2_core_ablations_batch16"
B22 = WORK / "1115-cold_start_posttraining_comparison_batch22/stage2_s0_feedback_v1"
POOL = Path("/mnt/workspace/compute-pool")
sys.path[:0] = [str(B22 / "frozen/main_train_v1"), str(B13 / "code"), str(POOL)]
import b13_common as common
from poollib.monitor import progress

common.TASKROOT = ROOT


def score_initialize():
    from b13_v2_fast_score import initialize
    initialize()


def score_only_changed(case, plans, changed):
    import numpy as np
    import b13_v2_metric as metric

    if not changed:
        return changed, {}
    metric.SCORER.begin((case["population"], case["token"]))
    scores = metric.score(dict(case=case, include_policy=True, records=[
        dict(arm=slot, noise=0, trajectory=plans[slot]) for slot in changed]))
    assert [s["arm"] for s in scores] == changed
    assert all(abs(s["baseline_ePDMS"]-case["base_own"][0]) < 1e-8 for s in scores)
    result = {key: np.asarray([s["policy"][key] for s in scores])[:,None]
              for key in ("terms", "components", "states", "weighted_metrics", "weighted_weights", "multiplicative")}
    result["conditional_own"] = np.asarray([s["conditional_ePDMS"] for s in scores])[:,None]
    result["conditional_marginal"] = np.asarray([s["population_marginal_scaled"] for s in scores])[:,None]
    return changed, result


def score_one(case, plans):
    import numpy as np
    import b13_v2_metric as metric
    pop, token = case["population"], case["token"]
    metric.SCORER.begin((pop, token))
    records = [dict(arm=k, noise=0, trajectory=plan) for k, plan in enumerate(plans[1:], 1)]
    scores = metric.score(dict(case=case, records=records, include_policy=True))
    base = metric.raw(pop, token)[0]
    previous = metric.raw(pop, case["previous"])[0] if case["previous"] else None
    rows = [metric.policy_record(base)] + [x["policy"] for x in scores]
    conditional_base = metric.final(base, metric.ec(base, previous) if previous else float("nan"))
    assert abs(conditional_base - case["base_own"][0]) < 1e-8
    assert all(abs(x["baseline_ePDMS"] - conditional_base) < 1e-8 for x in scores)
    result = {key: np.asarray([r[key] for r in rows])[:, None]
              for key in ("terms", "components", "states", "weighted_metrics",
                          "weighted_weights", "multiplicative")}
    result["conditional_own"] = np.asarray([conditional_base] + [r["conditional_ePDMS"] for r in scores])[:, None]
    result["conditional_marginal"] = np.asarray([0.] + [r["population_marginal_scaled"] for r in scores])[:, None]
    result["start_time"] = rows[0]["start_time"]
    return result


def worker(args):
    import numpy as np
    import torch
    from b13_il_library import Inputs

    target = args.out / f"rank{args.rank:04d}"
    target.mkdir(parents=True, exist_ok=True)
    manifest = common.read(B16 / "resources/PHYSICAL_INPUTS.json")
    cases_file = common.read(manifest["cases"]["path"])
    cases = cases_file["cases"]
    teacher = set(cases_file["teacher32"])
    reference = common.read(B16 / "resources/NEW_BASELINE.json")
    source = common.read(reference["feedback"]["path"])
    base_plans = np.load(source["arrays"]["trajectories"], mmap_mode="r")
    assert base_plans.shape[:3] == (len(cases), 33, 5)
    inputs = Inputs(reference["driver_conditions"]["path"])
    bank = common.read(args.bank)
    with np.load(bank["library"]["path"]) as data:
        delta = data["delta"].copy()
    assert delta.shape == (bank["K"] + 1, 384) and not delta[0].any()
    from mixed_runtime import MixedBank
    mixed = MixedBank(bank)
    parent = common.read(bank["source_bank"]["path"])
    legacy = parent["name"] == "spherical_k32"
    original = Path(common.read(ROOT/"feedback/spherical_k32/reused_s0_oracle_v1/COMPLETE.json")["original_five_noise_feedback_ref"]["path"])
    if legacy:
        old_pack = common.read(original)
        source_root = original.parents[3] / "formal/cases"
        source_teacher = np.load(old_pack["teacher_final"]["path"], allow_pickle=False)
        targets = source_teacher["final_states"]
        target_row = {int(i):j for j,i in enumerate(source_teacher["indices"])}
    else:
        source_root = ROOT / "feedback" / parent["name"] / "formal_v1"
        parent_width = sum(common.read(p)["ranks"] for p in source_root.glob("SHARD_*_COMPLETE.json"))
        assert parent_width >= 32 and parent_width % 16 == 0
    if args.mode == "smoke":
        populations = common.read(common.NV / "resources/DATA.json")["indices"]
        indices = [cases_file["teacher32"][0], populations["TUNE"][0], populations["TEST"][0]]
    elif args.mode == "gate16":
        indices = list(range(64))
    else:
        indices = list(range(len(cases)))
    if args.sample is not None:
        assert args.mode=="gate16"
        indices=common.read(args.sample)["indices"]
    indices = indices[args.rank::args.world]
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    started = time.monotonic()
    task = os.getenv("COMPUTE_POOL_TASK", "DSW")
    common.environment(f"feedback_legacy/{bank['name']}/{task}/{socket.gethostname()}/{args.rank}")
    # Compiler artifacts include per-process locking and are kept on node-local
    # scratch, separate from persistent experiment rows on the shared mount.
    compiler = tempfile.TemporaryDirectory(prefix=f"b23_inductor_{args.rank}_", dir="/tmp")
    for variable in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
        directory = Path(compiler.name) / variable.lower()
        directory.mkdir()
        os.environ[variable] = str(directory)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from b13_il_library import head
    from common_noise import SceneSampler
    sys.path.insert(0, str(B22 / "frozen/feedback_v1"))
    from b16_cross_kv import CrossKV
    model = head()
    cache = CrossKV(model)
    calls = 0
    pending = []
    stored = 0
    checked = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=2, mp_context=mp.get_context("spawn"), initializer=score_initialize,
    ) as scores:
        def finish(row):
            idx, plans, endpoints, result, path, saved, scene_deltas, clipped = row
            changed, new_scores = result.result()
            scored = dict(saved)
            for key, values in new_scores.items():
                scored[key][changed] = values
            arrays = dict(trajectories=plans[:, None], per_scene_delta=scene_deltas,
                          clipped=clipped, **scored)
            if endpoints is not None:
                arrays["teacher_final"] = endpoints
            assert all(np.isfinite(a).all() for a in arrays.values()), idx
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, index=np.int32(idx), **arrays)
            tmp.replace(path)

        for idx in indices:
            path = target / f"{idx:06d}.npz"
            if path.is_file():
                def audit_reused():
                    with np.load(path, allow_pickle=False) as old:
                        assert int(old["index"]) == idx
                        assert old["trajectories"].shape == (len(delta), 1, 8, 3)
                        assert old["terms"].shape == (len(delta), 1, 3)
                        assert (idx in teacher) == ("teacher_final" in old.files)
                common.retry(audit_reused)
                stored += 1
                continue
            case = cases[idx]
            assert case["global_index"] == idx
            data = inputs.one(idx)
            latent = torch.from_numpy(data["z"]).cuda()[None]
            mask = torch.from_numpy(data["mask"]).cuda()[None, :, None].float()
            aux = torch.from_numpy(data["aux"]).cuda()[None]
            k = len(delta)
            scene_delta, clipped = mixed.shifts(data)
            shifts = torch.from_numpy(scene_delta).cuda()
            changed = np.flatnonzero(np.any(scene_delta != delta, axis=1)).tolist()
            keys = ("terms", "components", "states", "weighted_metrics", "weighted_weights",
                    "multiplicative", "conditional_own", "conditional_marginal")
            if legacy:
                parent_proof = common.read(source_root/case["token"]/"COMPLETE.json")
                parent_file = Path(parent_proof["arrays"]["path"])
                assert parent_proof["index"] == idx and parent_proof["doses"][0] == 1.
                with np.load(parent_file, allow_pickle=False) as prior:
                    assert np.array_equal(prior["delta"][0], delta)
                    plans = prior["trajectories"][0, :, 0].copy()
                    endpoints = targets[target_row[idx]].copy() if idx in teacher else None
                    saved = {key: prior[key][0,:,0:1].copy() for key in keys}
                saved["start_time"] = parent_proof["start_time"]
            else:
                p = source_root / f"rank{idx%parent_width:04d}" / f"{idx:06d}.npz"
                with np.load(p, allow_pickle=False) as prior:
                    assert int(prior["index"]) == idx
                    plans = prior["trajectories"][:,0].copy()
                    endpoints = prior["teacher_final"].copy() if idx in teacher else None
                    saved = {key: prior[key].copy() for key in keys}
                    saved["start_time"] = float(prior["start_time"])
            assert np.array_equal(plans[0], base_plans[idx, 0, 0])
            with torch.no_grad():
                sampler = SceneSampler(model, latent, aux, case["token"])
                for slot in changed:
                    assert slot != 0
                    edited = latent + mask * shifts[slot][None,None]
                    cache.begin(True)
                    try:
                        endpoint, plan = sampler.sample(edited, noise=0)
                    finally:
                        cache.end()
                    calls += 1
                    if slot == 0:
                        error = float(np.max(np.abs(plan.cpu().numpy() - plans[0])))
                        assert error < 2e-4, (idx, error)
                        checked.append(error)
                    else:
                        plans[slot] = plan.cpu().numpy()
                    if endpoints is not None:
                        endpoints[slot] = endpoint[2].cpu().numpy()
            pending.append((idx, plans, endpoints, scores.submit(score_only_changed, case, plans, changed),
                            path, saved, scene_delta, clipped))
            if len(pending) >= 4:
                finish(pending.pop(0))
                stored += 1
                if stored % 4 == 0:
                    common.atomic(target / "LIVE.json", {"scenes": stored, "calls": calls})
        for row in pending:
            finish(row)
            stored += 1
    assert stored == len(indices)
    common.atomic(target / "COMPLETE.json", dict(status="COMPLETE_B23_S0_FEEDBACK_RANK",
                  bank=common.ref(args.bank), mode=args.mode, world=args.world, indices=indices,
                  scenes=stored, noises=[0], candidates=len(delta), G5_calls=calls,
                  cache_isolated_per_host_task_rank=True, native_Base_comparisons=len(checked), native_Base_max_error=max(checked, default=0.),
                  seconds=time.monotonic()-started, peak_bytes=torch.cuda.max_memory_allocated(),
                  physical_device=os.getenv("B23_PHYSICAL_DEVICE", "DSW")))
    print(target, stored, "S0 scenes", flush=True)


def launch(args):
    admitted = common.read(ROOT / "resources/NODE_PREFLIGHT_V2.json")
    assert socket.gethostname() in {row["node"] for row in admitted["rows"]}
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == 16
    args.out.mkdir(parents=True, exist_ok=True)
    n_worker = 16 * args.processes
    world = n_worker * args.shards
    offset = n_worker * args.shard
    count = len(common.read(args.sample)["indices"]) if args.sample is not None else (64 if args.mode=="gate16" else 115434)
    total = sum(len(range(r, count, world))
                for r in range(offset, offset + n_worker))
    runners = []
    started = time.monotonic()
    try:
        for j in range(n_worker):
            rank, device = offset + j, devices[j % 16]
            folder = args.out / f"rank{rank:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            log = (folder / f'{os.environ["COMPUTE_POOL_TASK"]}.log').open("x")
            command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "worker",
                       str(args.bank), str(args.out), "--mode", args.mode,
                       "--rank", str(rank), "--world", str(world)]
            if args.sample is not None:
                command += ["--sample", str(args.sample)]
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=device, B23_PHYSICAL_DEVICE=device))
            runners.append((child, log, folder))
        maximum = 0
        while any(r[0].poll() is None for r in runners):
            failed = [str(folder) for proc, _, folder in runners if proc.poll() not in (0, None)]
            if failed:
                raise RuntimeError(f"Feedback workers failed at {failed[:4]}")
            done = 0
            for _, _, folder in runners:
                p = folder / "COMPLETE.json"
                if not p.exists():
                    p = folder / "LIVE.json"
                if p.exists():
                    done += common.read(p)["scenes"]
            maximum = max(maximum, done)
            progress(maximum, total, "B23_S0_" + args.mode)
            time.sleep(8)
        assert all(proc.returncode == 0 for proc, _, _ in runners)
        receipts = [common.read(folder / "COMPLETE.json") for _, _, folder in runners]
        assert sum(x["scenes"] for x in receipts) == total
        assert len({x["physical_device"] for x in receipts}) == 16
        common.atomic(args.out / f"SHARD_{args.shard:02d}_COMPLETE.json",
                      dict(status="COMPLETE_B23_S0_FEEDBACK_SHARD", mode=args.mode,
                           bank=common.ref(args.bank), scenes=total, ranks=len(receipts),
                           devices=16, seconds=time.monotonic()-started,
                           G5_calls=sum(x["G5_calls"] for x in receipts), noises=[0]))
        progress(total, total, "B23_S0_" + args.mode)
    finally:
        for child, _, _ in runners:
            if child.poll() is None:
                child.terminate()
        for child, log, _ in runners:
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            log.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["worker", "launch"])
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=["smoke", "gate16", "formal"], default="formal")
    p.add_argument("--sample", type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--processes", type=int, default=1)
    args = p.parse_args()
    (worker if args.action == "worker" else launch)(args)
