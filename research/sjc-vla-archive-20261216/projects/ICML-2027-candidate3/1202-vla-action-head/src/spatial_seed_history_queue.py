"""Stage the fixed seed audit and development, and expose explicit formal submission commands."""

import argparse

import queue_job
from credit_inertia import publish, read
from spatial_seed_history import OUT, PANEL_SIZES, TASK, contract


PREFIX="c3-1202-spatial-seed-history"
FILES=("src/spatial_seed_history.py","src/spatial_seed_history_policy.py","src/spatial_seed_history_native.py",
       "src/spatial_seed_history_queue.py","notes/spatial-seed-history-contract.md",
       "configs/spatial_vlm-formal-v1/policy-specs.json","src/credit_inertia_agentinput.py",
       "src/credit_inertia_agentinput_export.py","src/native/score.py","src/native/score_many.py",
       "src/deploy_policy.py","src/spatial_vlm.py","src/cotrain_history_policy.py")


def submit(name,gpu,cpu,mem,priority,args,after=(),status=()):
    path=TASK/"evidence"/f"{name}-submission.json"
    status_paths=tuple(str(p.relative_to(TASK)) for p in status)
    if not path.exists():
        queue_job.submit(name,gpu,cpu,mem,priority,["python","-B","-u",*args],
                         code=FILES,after=after,status=status_paths)
    placed=read(path)
    if (placed["id"],placed["after"])!=(name,list(after)):
        raise ValueError("A bound per-seed job already uses a different receipt")
    return name


def names(scope):
    return {phase:f"{PREFIX}-{scope.lower()}-{phase}-v1" for phase in ("infer","policy","native","report")}


def run_scope(scope,demand=(),require=()):
    root=OUT/scope
    keys=names(scope)
    inference=submit(keys["infer"],16,44,162,11 if scope in ("TRAIN-audit","TUNE-dev") else 12,
                     ["src/spatial_seed_history.py","--scope",scope,"--world","16"],
                     after=demand,status=require)
    policy=submit(keys["policy"],0,36,114,12,
                  ["src/spatial_seed_history_policy.py","--scope",scope,"--workers","32"],
                  after=(inference,),status=(root/"INFERENCE.json",))
    extra=()
    gate=()
    if scope in ("TEST","NAVHARD"):
        extra=(names("TUNE-confirmation")["native"],)
        gate=(OUT/"TUNE-confirmation/NATIVE-COVERAGE.json",)
    native=submit(keys["native"],0,52,148,12,
                  ["src/spatial_seed_history_native.py",scope,"native","--workers","24","--shards","2"],
                  after=(policy,*extra),status=(root/"POLICY-PASS.json",*gate))
    jobs=[inference,policy,native]
    if scope in ("TRAIN-audit","TUNE-dev"):
        jobs.append(submit(keys["report"],0,4,18,12,["src/spatial_seed_history_native.py",scope,"report"],
                           after=(native,),status=(root/"NATIVE-COVERAGE.json",)))
    return jobs


def stage():
    smoke=OUT/"TRAIN-fixture/REPORT.json"
    proof=read(smoke)
    if (proof["status"],proof["contract"],proof["rows"])!=("PASS",contract("TRAIN-fixture"),4):
        raise ValueError("Expected the real four-log seed audit")
    early=run_scope("TRAIN-audit",require=(smoke,))
    develop=run_scope("TUNE-dev",(early[-1],),(OUT/"TRAIN-audit/REPORT.json",))
    return [*early,*develop]


def register_formal():
    inputs={scope:contract(scope) for scope in PANEL_SIZES}
    publish(TASK/"evidence/spatial-seed-history-registration-v1.json",
            {"status":"PASS","inputs":inputs,"formal":{"scope":["TUNE-confirmation","TEST","NAVHARD"],
              "command":"python -B src/spatial_seed_history_queue.py submit-formal",
              "inference_dependency":names("TUNE-dev")["report"],
              "TEST_and_NAVHARD_scoring_dependency":names("TUNE-confirmation")["native"],
              "earlier_confirmation_outcomes_disclosed":True,"no_target_beta_selection":True}})


def formal():
    config=read(TASK/"evidence/spatial-seed-history-registration-v1.json")
    if config["status"]!="PASS" or any(config["inputs"][scope]!=contract(scope)
                                       for scope in ("TUNE-confirmation","TEST","NAVHARD")):
        raise ValueError("Expired or changed independent seed formal registration")
    jobs=[]
    for scope in ("TUNE-confirmation","TEST","NAVHARD"):
        jobs+=run_scope(scope,(names("TUNE-dev")["report"],),(OUT/"TUNE-dev/REPORT.json",))
    return jobs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("stage","register-formal","submit-formal"))
    a=p.parse_args()
    if a.action=="register-formal":
        register_formal()
    else:
        print("\n".join(stage() if a.action=="stage" else formal()))
