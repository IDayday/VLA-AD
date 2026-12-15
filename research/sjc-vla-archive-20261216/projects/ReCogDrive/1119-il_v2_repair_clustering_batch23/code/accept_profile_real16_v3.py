"""Accept the completed 16-card outputs without rerunning any of their trajectories."""
from pathlib import Path
import os

import numpy as np

from accept_feedback_profile import compare
from dispatch_workflows_v2 import ROOT, read, ref, save, stamp

OUT = ROOT/"engineering/feedback_concurrency_real16_v2"


def main():
    from s0_feedback_v2 import common
    common.environment(f"feedback_real16_profile_accept/{os.getpid()}","v2")
    from merge_s0 import edge_table

    names = ("standard","exact","batched")
    folders = {name:OUT/name for name in names}
    receipts = {name:read(p/"COMPLETE.json") for name,p in folders.items()}
    files = {name:{int(f.stem):f for f in p.glob("rank*/*.npz")} for name,p in folders.items()}
    assert all(len(d) == 128 for d in files.values())
    assert all(r["G5_calls"] == 21504 and not r["only_TRAIN"] is False for r in receipts.values())
    data = {}
    physical = read(ROOT.parent/"1106-il_v2_core_ablations_batch16/resources/PHYSICAL_INPUTS.json")
    cases = read(physical["cases"]["path"])["cases"]
    ids = sorted(files["standard"])
    lookup = {c["token"]:c["global_index"] for c in cases}
    source = read(ROOT/"screening/hierarchy_v1/COMPLETE.json")
    slots = max(source["cuts"], key=lambda x:(x["K"],x["method"]))["arm_ids"]
    for name in names:
        errors, equal = compare(files[name],files["standard"])
        changed_discrete, edges_disagree, edge_pairs = 0, 0, 0
        for i in ids:
            with np.load(files[name][i]) as actual,np.load(files["standard"][i]) as orig:
                x,y=actual["components"],orig["components"]
                # All integer-valued safety/compliance scores retain their original levels.
                discrete=np.isin(y,[0., .5, 1.])
                changed_discrete += int((x[discrete]!=y[discrete]).sum())
                previous=cases[i]["previous"]
                if not previous or lookup[previous] not in files[name]:
                    continue
                j=lookup[previous]
                with np.load(files[name][j]) as an,np.load(files["standard"][j]) as bn:
                    e0=edge_table(orig["states"][slots],bn["states"][slots],float(orig["start_time"]-bn["start_time"]))
                    e1=edge_table(actual["states"][slots],an["states"][slots],float(actual["start_time"]-an["start_time"]))
                edges_disagree+=int((e0!=e1).sum())
                edge_pairs+=e0.size
        strict = all(value for key,value in equal.items() if key!="states") and errors["states"]<1e-12 and not edges_disagree
        r=receipts[name]
        data[name]=dict(exact_candidate_trajectories_and_scores=strict,
             max_abs=errors, bit_identical=equal, discrete_fields_changed=changed_discrete,
             exact_ec_pairs=edges_disagree==0, EC_edges_compared=edge_pairs, EC_edges_changed=edges_disagree,
             seconds=r["wall_seconds"], throughput=r["G5_calls"]/r["wall_seconds"],
             peak_allocated_per_worker_bytes=r["peak_GPU_bytes"], source=ref(folders[name]/"COMPLETE.json"))
    assert data["exact"]["exact_candidate_trajectories_and_scores"]
    assert data["exact"]["EC_edges_compared"]>0
    chosen=max((n for n in names if data[n]["exact_candidate_trajectories_and_scores"]),
               key=lambda n:data[n]["throughput"])
    save(OUT/"COMPLETE.json",dict(status="PASS_B23_REAL16_FEEDBACK_THROUGHPUT",time=stamp(),
         validated_scenes=128,production=chosen,all_results=data,
         exact_means_equal_trajectories_metric_terms_and_EC=True,
         CPU_world_state_roundoff_tolerance=1e-12,formal_feedback_requires_exact_replay=True,
         all_three_existing_GPU_outputs_reused_without_RERUN=True))
    print({k:(round(v["throughput"],2),v["exact_candidate_trajectories_and_scores"],v["EC_edges_changed"]) for k,v in data.items()},flush=True)


if __name__=="__main__":
    main()
