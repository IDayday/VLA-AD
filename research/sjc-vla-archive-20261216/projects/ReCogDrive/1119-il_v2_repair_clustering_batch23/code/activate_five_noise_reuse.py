"""Wire exact historical reuse into the still-blocked spherical mixed evaluation."""
from pathlib import Path
import sys

from activate_batched_feedback import attempted, clone, QUEUE, TASKS
from dispatch_workflows_v2 import CODE, ROOT, read, save, ref, stamp

PREFIX="b23_workflow_spherical_k32_selected_ops_"
PROOF=ROOT/"engineering/HISTORICAL_FIVE_NOISE_REUSE_GATE.json"
PLAN=ROOT/"resources/HISTORICAL_FIVE_NOISE_REUSE_DAG.json"
DONE=ROOT/"resources/HISTORICAL_FIVE_NOISE_REUSE_ACTIVE.json"
ARCHIVE=QUEUE/"archive/b23_spherical_mixed_five_noise_v1"
REPLAY=CODE/"selected_policy_v2.py"
EVAL=CODE/"evaluate_policy_v3.py"


def any_dependency_incomplete(task):
    for dep in task["after"]:
        r=QUEUE/"results"/(dep+".json")
        if not r.is_file() or read(r)["status"]!="COMPLETE":
            return True
    return False


def main():
    assert read(PROOF)["status"]=="PASS_B23_ORIGINAL_FIVE_NOISE_REUSE"
    if DONE.exists():
        return
    if not PLAN.exists():
        available={p.stem:read(p) for p in TASKS.glob(PREFIX+"*.json")}
        direct={k:t for k,t in available.items() if t["argv"][3].endswith("/selected_policy.py")}
        assert len(direct)==3
        assert all(not attempted(k) and any_dependency_incomplete(t) for k,t in direct.items())
        nodes=direct.copy()
        while True:
            next_={k:t for k,t in available.items() if k not in nodes and any(d in nodes for d in t["after"])}
            if not next_:
                break
            assert all(not attempted(k) for k in next_)
            nodes.update(next_)
        versions={k:k+"_reuse2" for k in nodes}
        save(PLAN,dict(status="B23_PLAN_EXACT_FIVE_NOISE_REUSE",proof=ref(PROOF),specs=nodes,
                       map=versions,root=list(direct),time=stamp(),all_v1_roots_unclaimed_and_blocked=True))
    plan=read(PLAN)
    ARCHIVE.mkdir(exist_ok=True)
    for id,t in plan["specs"].items():
        source=TASKS/(id+".json")
        assert not attempted(id)
        if source.exists():
            if id in plan["root"]:
                assert any_dependency_incomplete(t)
            assert not (ARCHIVE/source.name).exists()
            source.rename(ARCHIVE/source.name)
    for id,t in plan["specs"].items():
        spec=dict(t)
        argv=list(spec["argv"])
        base=Path(argv[3]).name
        if base in ("selected_policy.py","evaluate_policy_v2.py"):
            code=REPLAY if base=="selected_policy.py" else EVAL
            argv[3]=str(code)
            spec["argv"]=argv
            added={str(k):ref(k)["sha256"] for k in [code,REPLAY,CODE/"five_noise_reuse.py",PROOF]}
            spec["code_files"]=dict(spec["code_files"],**added)
        clone(spec,plan["map"][id],plan["map"],False,PROOF,None)
    save(DONE,dict(status="ACTIVE_B23_EXACT_FIVE_NOISE_REUSE",time=stamp(),
          plan=ref(PLAN),tasks=plan["map"],no_scientific_scope_changed=True))
    print("B23 spherical mixed ordinary policies now reuse exact unchanged five-noise trajectories",flush=True)


if __name__=="__main__":
    main()
