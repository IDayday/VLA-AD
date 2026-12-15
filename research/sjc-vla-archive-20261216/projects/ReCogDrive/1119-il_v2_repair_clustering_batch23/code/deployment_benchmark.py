"""Measure matched original-image single-request latency on the accepted bank."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frozen/workflow_v1"))
from b21_common_v1 import W, read, ref, save, stamp, progress

B21 = W / "1113-minimal_repair_workflow_cost_batch21"
B22 = W / "1115-cold_start_posttraining_comparison_batch22/stage2_s0_feedback_v1"
ORIGINAL_PANEL = B21 / "stage2_inference_cost_v1/manifests/PROTOCOL.json"
SRC = W / "1106-il_v2_k32_cross_benchmark_evaluation"


def initialise():
    from b21_native_setup_v1 import native_setup
    native_setup("deployment/" + str(os.getpid()))
    driver = W / "1106-il_v2_k32_cross_benchmark_evaluation"
    sys.path[:0] = [str(driver/"frozen/performance_v1"), str(driver/"code"),
                   str(W/"1106-il_v2_core_ablations_batch16/code")]
    sys.path[:0] = ["/mnt/yehr_workspace/DrivoR", "/mnt/yehr_workspace/DrivoR/nuplan-devkit"]
    import navsim.agents
    agent_path = "/mnt/yehr_workspace/DrivoR/navsim/agents"
    if agent_path not in navsim.agents.__path__:
        navsim.agents.__path__.append(agent_path)


def reference_trajectories(config, choice_file, bank, workflow):
    wf = workflow
    model = read(wf / "F_FROZEN_SELECTION.json")
    epoch = model["epoch"]
    found = next(r for r in read(choice_file)["rows"] if r["epoch"] == epoch)
    pack = np.load(found["result"]["path"], allow_pickle=False)
    ids, choices = pack["indices"], pack["choice"]
    meta = read(ORIGINAL_PANEL)
    indices = np.array(meta["main_indices"], np.int64)
    id_map = {int(i):j for j,i in enumerate(ids)}
    physical = read(W / "1106-il_v2_core_ablations_batch16/resources/PHYSICAL_INPUTS.json")
    definitions = read(physical["cases"]["path"])["cases"]
    reference_file = Path(read(ROOT/"feedback/spherical_k32/reused_s0_oracle_v1/COMPLETE.json")
                          ["original_five_noise_feedback_ref"]["path"])
    all_baseline = np.load(read(reference_file)["arrays"]["trajectories"], mmap_mode="r")
    cache_identity = ref(W / "1106-il_v2_core_ablations_batch16/resources/PHYSICAL_INPUTS.json")["sha256"][:16]
    deltas = np.load(read(config)["delta_path"], mmap_mode="r")
    pos_path = ROOT / "feedback" / bank / "merged_v1/trajectories.npy"
    bank_trajectories = np.load(pos_path, mmap_mode="r") if bank != "spherical_k32" else all_baseline
    reference = {}
    from hashlib import sha256
    from five_noise_reuse import SphericalFeedback
    historical=SphericalFeedback(read(config))
    for i in indices:
        s = int(choices[id_map[i]])
        if bank == "spherical_k32":
            trajectory = all_baseline[i,s].copy()
        elif not s:
            trajectory = all_baseline[i,0].copy()
        else:
            delta = deltas[s] if deltas.ndim == 2 else deltas[i,s]
            if not delta.any():
                trajectory = all_baseline[i,0].copy()
            else:
                if historical.matches(s,delta):
                    actual=historical.record(definitions[i],s,delta)
                    trajectory=np.concatenate([bank_trajectories[i,s,:1],actual[3]])
                    reference[int(i)]=(s,trajectory)
                    continue
                cache_file = ROOT / "selected_policy_cache" / f"v1_{cache_identity}" / f"{i:06d}" / (sha256(delta.tobytes()).hexdigest()+".npz")
                with np.load(cache_file, allow_pickle=False) as z:
                    assert str(z["token"]) == definitions[i]["token"]
                    trajectory = np.concatenate([bank_trajectories[i,s,:1], z["plans"]])
        reference[int(i)] = (s, trajectory)
    return reference, model


def main(a):
    initialise()
    import torch
    from runtime_perf_b23_v1 import Runtime, payload
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    cfg = read(a.config)
    bank = read(cfg["bank"])["name"]
    target = B22/"REPAIR_S0/workflow_v1" if a.b22_ref else Path(cfg["workflow_root"])
    reference, chosen = reference_trajectories(a.config, a.choices, bank, target)
    if a.b22_ref:
        initial = read(target/"A_READY_V1.json")["weights"]
    elif cfg.get("reused_A"):
        initial = read(cfg["reused_A"])["weights"]
    else:
        initial = ref(target / "runs" / cfg["name"] / "formal/epoch4/weights.pt")
    scorer = chosen["weights"]
    assert ref(initial["path"]) == initial and ref(scorer["path"]) == scorer
    panel = read(ORIGINAL_PANEL)
    bank_runtime = Runtime(dict(config=ref(a.config), auxiliary=initial, scorer=scorer, Base_only=False))
    cases = {r["index"]:r for r in panel["cases"]}
    ids = panel["main_indices"][:a.limit] if a.limit else panel["main_indices"]
    variant = "fast_batch_kv_overlap"
    a.out.mkdir(parents=True, exist_ok=False)
    begin = time.monotonic()
    maximum = 0.
    checks = []
    try:
        for i in ids:
            observed, gold = reference[i]
            errors = []
            for n in range(5):
                result = bank_runtime.run(payload(cases[i]), variant=variant, output_noise=n)
                assert result["choice"] == observed, (i, n, result["choice"], observed)
                err = float(np.abs(np.asarray(result["trajectory"],np.float32) - gold[n]).max())
                assert err < 2e-4, (i,n,err)
                errors.append(err)
            maximum = max(maximum, *errors)
            checks.append(dict(index=i, max_error=max(errors)))
        if a.limit:
            save(a.out/"COMPLETE.json", dict(status="PASS_B23_DEPLOYMENT_FUNCTIONAL_GATE", data=ref(a.config),
                 max_trajectory_error=maximum, scene_choices_exact=True, five_noise_outputs=True, scenes=len(ids)))
            return
        warm = panel["warm_indices"]
        for j in range(32):
            bank_runtime.run(payload(cases[warm[j%len(warm)]]), variant=variant)
        rows = []
        with ThreadPoolExecutor(1) as reader:
            for r in range(5):
                order = np.random.default_rng(2026111380+r).permutation(ids)
                task = reader.submit(payload,cases[int(order[0])])
                for j,i in enumerate(order):
                    start = time.perf_counter()
                    raw = task.result()
                    io_wait = time.perf_counter()-start
                    if j+1 < len(order):
                        task = reader.submit(payload, cases[int(order[j+1])])
                    result = bank_runtime.run(raw, variant=variant)
                    s,g = reference[int(i)]
                    assert result["choice"] == s and float(np.abs(np.asarray(result["trajectory"])-g[0]).max()) < 2e-4
                    result.update(repetition=r,prefetch_wait_ms=io_wait*1000)
                    rows.append(result)
                    if len(rows)%16==0:
                        progress(len(rows),len(ids)*5,"B23_full_raw_deployment")
        metric = [r["end_to_end_ms"] for r in rows]
        construction = [
            sum(end-start for stage,start,end in r["intervals"] if stage == "expert_construction")
            for r in rows
        ]
        save(a.out/"TIMINGS.json",dict(rows=rows))
        save(a.out/"COMPLETE.json",dict(status="PASS_B23_FULL_RAW_DEPLOYMENT", time=stamp(),
             P50_ms=float(np.quantile(metric,.50)), P95_ms=float(np.quantile(metric,.95)),
             scenes=len(ids), repetitions=5, warmup=32, raw_current_front=True, no_cached_inputs=True,
             peak_allocated_GiB=max(r["peak_allocated_bytes"] for r in rows)/(2**30),
             expert_construction_instrumented_span_P50_ms=float(np.median(construction)),
             hw=torch.cuda.get_device_name(0), pod=socket.gethostname(), exact_choices=True,
             max_trajectory_error=maximum, wall_seconds=time.monotonic()-begin, proof=ref(a.out/"TIMINGS.json"),
             equivalence=save_equivalence(a,checks), configuration=ref(a.config), variant=variant))
    finally:
        bank_runtime.pool.shutdown(wait=True)


def save_equivalence(a, checks):
    path = a.out / "RAW_EQUIVALENCE.json"
    save(path, dict(choices_identical=True, rows=checks, all_five_real_noise_plans_checked=True))
    return ref(path)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config",type=Path);p.add_argument("choices",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--b22-ref",action="store_true")
    main(p.parse_args())
