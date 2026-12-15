"""Test real 16-card cumulative throughput and preserve exact-science admission."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from accept_feedback_profile import compare
from dispatch_workflows import ROOT, save, ref, read, stamp
from b21_common_v1 import progress

CODE = ROOT / "code"


def main():
    base = ROOT/"engineering/feedback_concurrency_v1/ACCEPTED_PROFILE_V1.json"
    assert read(base)["variants"]["reuse_noise"]["strict_equal"]
    out = ROOT/"engineering/feedback_concurrency_real16_v2"
    manifest = ROOT/"screening/hierarchy_v1/COMPLETE.json"
    runs = []
    clean_env = dict(os.environ)
    clean_env.pop("COMPUTE_POOL_RUN_DIR",None)
    for name, script, workers, extra in (
        ("standard","panel_feedback.py",2,[]),
        ("exact","panel_feedback_v2.py",3,[]),
        ("batched","panel_feedback_batch_v1.py",2,["--candidate-batch","4"]),
    ):
        target = out/name
        subprocess.run([sys.executable,"-u","-B", str(CODE/script), "launch",
                        str(manifest),str(target),"--limit","128","--processes",str(workers),*extra],check=True,env=clean_env)
        r = read(target/"COMPLETE.json")
        assert r["scenes"]==128 and r["G5_calls"]==21504
        paths = {int(p.stem):p for p in target.glob("rank*/*.npz")}
        assert len(paths) == 128
        runs.append((name,r,paths))
        progress(len(runs),3,"B23_actual16_throughput_profiles")
    data = {}
    for key,r,files in runs:
        max_abs, exact = compare(files,runs[0][2])
        binary_violations=0
        for index,path in files.items():
            with np.load(path) as actual,np.load(runs[0][2][index]) as orig:
                x,y=actual["components"],orig["components"]
                is_discrete=np.isin(y,[0.,1.])
                binary_violations+=int((x[is_discrete] != y[is_discrete]).sum())
        data[key] = dict(seconds=r["wall_seconds"], throughput=r["G5_calls"]/r["wall_seconds"],
                        exact=all(exact.values()), max_abs=max_abs, changed_discrete_fields=binary_violations,
                        peak_allocated_per_worker_bytes=r["peak_GPU_bytes"])
    assert data["exact"]["exact"], data["exact"]
    chosen = max((k for k in data if data[k]["exact"]),key=lambda k:data[k]["throughput"])
    save(out/"COMPLETE.json",dict(status="PASS_B23_REAL16_FEEDBACK_THROUGHPUT",time=stamp(),validated_scenes=128,
         DSW=ref(base),production=chosen,all_results=data,formal_feedback_requires_exact_replay=True))
    print(data,flush=True)


if __name__=="__main__":
    main()
