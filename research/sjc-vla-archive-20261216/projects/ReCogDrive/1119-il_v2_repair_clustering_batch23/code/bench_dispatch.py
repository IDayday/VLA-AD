"""Measure required deployment graphs on matched blinded-to-TEST representatives."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import ExitStack

from dispatch_workflows_v2 import CODE, ROOT, B22, read, ref, save, stamp, submit
from b21_common_v1 import progress

BENCH_SOURCES = [
    CODE/"deployment_benchmark.py", CODE/"runtime_perf_b23_v1.py",
    CODE/"five_noise_reuse.py",
    CODE/"mixed_runtime.py", CODE/"operator_screen.py", CODE/"build_banks.py", CODE/"hierarchy_panel.py",
]
GATES = ROOT/"engineering/deployment_dsw_v2/COMPLETE.json"


def prepare(scientific, planned):
    status = read(scientific)
    assert status["status"] == "PASS_B23_FULL_SCIENTIFIC_WORKFLOWS"
    cuts = read(ROOT/"screening/hierarchy_v1/decision/COMPLETE.json")
    required = {"spherical_k32","spherical_k48","dbscan_k11",*(x["bank"] for x in cuts["winners"])}
    plans=[]
    for row in status["rows"]:
        bank = read(row["library"]["path"])
        if bank.get("equivalent_to"):
            continue
        if row["design"] == "translation":
            if row["group"] not in required:
                continue
        else:
            assert bank["status"] == "FROZEN_B23_MIXED_BANK"
        if row["group"] == "spherical_k32" and row["design"] == "translation":
            chosen = next(x for x in row["seeds"] if x["seed"]==20261027)
            config = ROOT/"workflows/spherical_k32/v1/s20261027.json"
            wf = B22/"REPAIR_S0/workflow_v1"
            extra = ["--b22-ref"]
        else:
            chosen = max(row["seeds"],key=lambda x:(x["population"]["TUNE"]["score"],-x["seed"]))
            config = Path(chosen["config"]["path"])
            wf = Path(read(config)["workflow_root"])
            extra=[]
        path = wf/"F_choices/TEST/formal/COMPLETE.json"
        assert all(p.is_file() for p in (config,path))
        plans.append(dict(name=bank["name"], config=ref(config), choice=ref(path),
                         extra=extra, seed=chosen["seed"], TUNE=chosen["population"]["TUNE"]["score"]))
    assert 1 <= len(plans) <= 16
    save(planned,dict(status="FROZEN_B23_LATENCY_REPRESENTATIVES",time=stamp(),entries=plans,
         chosen_without_TEST_scores=True,matched_128_raw_images=True,DSW=ref(GATES)))
    return planned


def run(plans, out, gate):
    pairs = read(plans)["entries"]
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    cpus = sorted(os.sched_getaffinity(0))
    assert len(devices)==16 and len(cpus)>=8*16
    assert len(pairs) <= len(devices)
    out.mkdir(parents=True,exist_ok=False)
    with ExitStack() as stack:
        tasks=[]
        try:
            for i, device in enumerate(devices):
                # Extra cards repeat the same measured graphs with distinct logs.
                j = i % len(pairs)
                e = pairs[j]
                folder = out / f"card{i:02d}"
                log = stack.enter_context((out/f"card{i:02d}.log").open("x"))
                own = cpus[i*8:(i+1)*8]
                def affinity(allowed=own):
                    os.sched_setaffinity(0,allowed)
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=device)
                env.pop("COMPUTE_POOL_RUN_DIR",None)
                args = [sys.executable,"-u","-B",str(CODE/"deployment_benchmark.py"),
                        e["config"]["path"],e["choice"]["path"],str(folder),*e["extra"]]
                if gate:
                    args += ["--limit","4"]
                tasks.append((subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env,
                                               preexec_fn=affinity),folder,e))
            while any(proc.poll() is None for proc,_,_ in tasks):
                failed = [(str(folder),proc.returncode) for proc,folder,_ in tasks if proc.poll() not in [None,0]]
                if failed:
                    raise RuntimeError(failed)
                complete = sum((folder/"COMPLETE.json").exists() for _,folder,_ in tasks)
                progress(complete,16,"B23_matched_deployment_gate" if gate else "B23_matched_deployment_timing")
                time.sleep(12)
            assert all(p.returncode==0 for p,_,_ in tasks)
        finally:
            for proc,_,_ in tasks:
                if proc.poll() is None:
                    proc.terminate()
            for proc,_,_ in tasks:
                proc.wait()
    groups = {}
    for _,folder,e in tasks:
        result = read(folder/"COMPLETE.json")
        assert result["status"] == ("PASS_B23_DEPLOYMENT_FUNCTIONAL_GATE" if gate else "PASS_B23_FULL_RAW_DEPLOYMENT")
        groups.setdefault(e["name"],[]).append((result,ref(folder/"COMPLETE.json")))
    rows=[]
    for e in pairs:
        siblings = groups[e["name"]]
        d,path = siblings[0]
        values = dict(name=e["name"],receipt=path,strict_same_choices=True,
                      all_replicates=[r for _,r in siblings])
        if not gate:
            values.update({k:d[k] for k in ("P50_ms","P95_ms","peak_allocated_GiB","hw","max_trajectory_error",
                                          "expert_construction_instrumented_span_P50_ms")})
        rows.append(values)
    save(out/"COMPLETE.json",dict(status="PASS_B23_DEPLOYMENT_REAL16" if gate else "PASS_B23_MATCHED_DEPLOYMENT",
                                  time=stamp(),rows=rows,scope=ref(plans),devices=16))


def dispatch(scientific):
    manifest=ROOT/"resources/DEPLOYMENT_COMPARISON_V1.json"
    if not manifest.exists():
        prepare(scientific,manifest)
    gate=submit("b23_deployment_actual16_v1",
                [CODE/"bench_dispatch.py", "run",manifest,ROOT/"deployment/real16_v1","--gate"],
                files=BENCH_SOURCES+[GATES,manifest],priority=18,cpus=128,mem=580,exclusive=True)
    submit("b23_deployment_raw_formal_v1",
           [CODE/"bench_dispatch.py","run",manifest,ROOT/"deployment/formal_v1"],after=[gate],
           files=BENCH_SOURCES+[GATES,manifest],priority=18,cpus=128,mem=580,exclusive=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["run","dispatch"])
    p.add_argument("input",type=Path)
    p.add_argument("out",type=Path,nargs="?")
    p.add_argument("--gate",action="store_true")
    a=p.parse_args()
    if a.mode=="run":
        run(a.input,a.out,a.gate)
    else:
        dispatch(a.input)
