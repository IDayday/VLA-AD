"""Freeze and dispatch the same-K spherical control without touching active tasks."""
import argparse
from pathlib import Path
import time

from dispatch_workflows_v2 import CODE, ROOT, TASKS, dispatch, read, ref, save, stamp, submit

BANK = ROOT/"libraries/spherical_k48/COMPLETE.json"
DSW = ROOT/"engineering/spherical_k48_dsw_v1"
CHECK = ROOT/"engineering/bank_microbatch_v2/spherical_k48/COMPLETE.json"
GATE = "b23_spherical_k48_real16_v1"
DISPATCH = ROOT/"resources/SPHERICAL_K48_DISPATCH_V1.json"


def fit():
    if BANK.exists():
        return
    import numpy as np
    from build_banks import Sources

    started = time.monotonic()
    src = Sources()
    geo = src.geo
    geo.K_MENU = tuple(range(1,49))
    basis = src.original["basis"]
    rms = np.sqrt(np.square(src.delta).mean(1))
    g = geo.geometry(basis,dict(view="valid_shared384"),np.full(len(rms),.5),src.delta,rms)
    identity = src.original["cluster"]["cache_identity"]["fit_identity"]
    fit = geo.cluster(g,"C_to_P",48,src.tokens.tolist(),src.sessions.tolist(),identity)
    assert fit["status"]=="VALID_DIRECTION_CLUSTER" and len(set(fit["labels"]))==48
    src.publish("spherical_k48",fit["labels"][src.active],dict(
        method="spherical_kmeans", purpose="same-K control for Ward",
        only_TRAIN=True, reference_K32_fit_identity=identity, restarts=20,
        selected_restart=fit["selected_restart"], angular_objective=fit["objective"],
        cache_key=fit["cache_key"], cache_identity=fit["cache_identity"],
        wall_seconds=time.monotonic()-started))


def verify_dsw():
    import numpy as np

    receipt = read(DSW/"rank0000/COMPLETE.json")
    assert receipt["noises"] == [0] and receipt["indices"] and receipt["candidates"] == 49
    assert receipt["mode"] == "smoke" and receipt["bank"] == ref(BANK)
    for i in receipt["indices"]:
        p = DSW/"rank0000"/f"{i:06d}.npz"
        with np.load(p,allow_pickle=False) as f:
            assert f["trajectories"].shape == (49,1,8,3)
            assert f["components"].shape == (49,1,6)
            assert all(np.isfinite(f[k]).all() for k in ("trajectories","components","terms"))
    save(DSW/"COMPLETE.json",dict(status="PASS_B23_K48_REAL_S0_DSW",time=stamp(),bank=ref(BANK),
         raw=ref(DSW/"rank0000/COMPLETE.json"),scenes=len(receipt["indices"]),candidates=49))


def submit_gate():
    dsw = DSW/"COMPLETE.json"
    assert read(dsw)["status"] == "PASS_B23_K48_REAL_S0_DSW"
    submit(GATE,[CODE/"bank_batch_acceptance_v2.py",BANK,CHECK.parent],
           files=[BANK,Path(read(BANK)["library"]["path"]),dsw,
               *(CODE/p for p in ("gate_translation_exact_v1.py","gate_translation_batch_v1.py",
                                  "candidate_batch.py","accept_feedback_profile.py","common_noise.py",
                                  "s0_feedback.py","s0_feedback_v2.py","merge_s0.py"))],
           priority=19,cpus=160,mem=460)


def dispatch_formal():
    if DISPATCH.exists() or not CHECK.is_file():
        return
    queue = TASKS.parent/"results"/(GATE+".json")
    if not queue.is_file() or read(queue)["status"] != "COMPLETE":
        return
    proof = read(CHECK)
    assert proof["bank"] == ref(BANK) and proof["EC_entries_checked"] > 0
    assert proof["status"] in ("PASS_B23_BANK_MICROBATCH","FALLBACK_B23_BANK_TO_INDIVIDUAL")
    batched = proof["status"] == "PASS_B23_BANK_MICROBATCH"
    file = "s0_feedback_candidate_batch_v1.py" if batched else "s0_feedback_v3.py"
    files = [BANK,Path(read(BANK)["library"]["path"]),CHECK,CODE/"common_noise.py",
             CODE/"s0_feedback_v2.py",CODE/"candidate_batch.py"]
    root = ROOT/"feedback/spherical_k48"
    pieces = [
        submit(f"b23_s0_spherical_k48_part{shard}_v1",
               [CODE/file,"launch",BANK,root/"formal_v1","--mode","formal","--shard",shard,
                "--shards",4,"--processes",2],after=[GATE],files=files,priority=29+shard,cpus=160,mem=520)
        for shard in range(4)
    ]
    merged = submit("b23_merge_spherical_k48_s0_v1",
                    [CODE/"merge_s0.py",BANK,root/"formal_v1",root/"merged_v1"],
                    after=pieces,files=[BANK,CODE/"s0_feedback.py"],priority=24,gpus=0,cpus=15,mem=28)
    dispatch("spherical_k48",merged)
    save(DISPATCH,dict(status="SUBMITTED_B23_K48_MATCHED_CONTROL",time=stamp(),
            bank=ref(BANK),gate=ref(CHECK),microbatched=batched,shards=pieces,merged=merged))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","verify-dsw","gate","formal"))
    action=p.parse_args().action
    {"fit":fit,"verify-dsw":verify_dsw,"gate":submit_gate,"formal":dispatch_formal}[action]()
