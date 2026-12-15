"""Run the independent head development test and automatically stage admitted formal panels."""

import argparse

import queue_job
from cotrain_history import HOME, SIZES, TASK, contract
from credit_inertia import identity, publish, read


PREFIX = "c3-1202-cotrain-history"
FILES = ("src/cotrain_history.py","src/cotrain_history_policy.py","src/cotrain_history_report.py",
         "src/cotrain_history_queue.py","notes/cotrain-history-contract.md",
         "configs/cotrain-formal-full-v1/policies.json","src/credit_inertia_agentinput.py",
         "src/credit_inertia_agentinput_export.py","src/native/score.py","src/native/score_many.py",
         "src/clean_head.py","src/deploy_policy.py")


def enqueue(name, gpu, cpu, mem, prior, args, after=(), status=()):
    receipt=TASK/"evidence"/f"{name}-submission.json"
    required=tuple(str(path.relative_to(TASK)) for path in status)
    if not receipt.exists():
        queue_job.submit(name,gpu,cpu,mem,prior,["python","-B","-u",*args],
                         code=FILES,after=after,status=required)
    saved=read(receipt)
    if saved["id"]!=name or saved["after"]!=list(after):
        raise ValueError("Bound independent-history queue identity changed")
    return name


def phase(scope, dependencies=(), require=None):
    kind=scope.lower()
    root=HOME/scope
    gate=HOME/"TUNE-dev/SELECTION.json" if scope!="TUNE-dev" else HOME/"TRAIN-fixture/SELECTION.json"
    if scope=="TUNE-dev":
        if read(gate)["result"]!="ENGINEERING_ONLY":
            raise ValueError("The actual four-request end-to-end check is required")
    elif read(gate)["result"]!="UPGRADE":
        raise ValueError("The independently frozen formal policy did not pass development")
    begin=enqueue(f"{PREFIX}-{kind}-infer-v1",16,44,178,11 if scope=="TUNE-dev" else 12,
                  ["src/cotrain_history.py","--scope",scope,"--world","16"],status=(gate,))
    policy=enqueue(f"{PREFIX}-{kind}-policy-v1",0,36,80,12,
                   ["src/cotrain_history_policy.py","--scope",scope,"--workers","32"],
                   after=(begin,),status=(root/"INFERENCE.json",))
    deps=(policy,*dependencies)
    native_proofs=(root/"POLICY-PASS.json",)
    if require is not None:
        native_proofs=(*native_proofs,require)
    native=enqueue(f"{PREFIX}-{kind}-native-v1",0,52,148,12,
                  ["src/cotrain_history_report.py",scope,"native","--workers","24","--shards","2"],
                  after=deps,status=native_proofs)
    return [begin,policy,native]


def dev():
    scope="TUNE-dev"
    root=HOME/scope
    tasks=phase(scope)
    choose=enqueue(f"{PREFIX}-dev-selection-v1",0,6,30,12,
                   ["src/cotrain_history_report.py",scope,"select"],after=(tasks[-1],),status=(root/"COVERAGE.json",))
    follow=enqueue(f"{PREFIX}-formal-dispatch-v1",0,2,8,12,
                   ["src/cotrain_history_queue.py","dispatch"],after=(choose,),status=(root/"SELECTION.json",))
    return [*tasks,choose,follow]


def dispatch():
    path=HOME/"TUNE-dev/SELECTION.json"
    selection=read(path)
    if (selection["status"],selection["scope"],selection["rows"],selection["contract"])!=(
            "PASS","TUNE-dev",SIZES["TUNE-dev"],contract("TUNE-dev")) or selection["result"] not in ("STOP","UPGRADE"):
        raise ValueError("No verified frozen development promotion decision")
    if selection["result"]=="UPGRADE":
        confirmation=phase("TUNE-confirmation")
        accepted=HOME/"TUNE-confirmation/COVERAGE.json"
        jobs=confirmation+phase("TEST",(confirmation[-1],),accepted)+phase("NAVHARD",(confirmation[-1],),accepted)
    else:
        jobs=[]
    publish(HOME/"TUNE-dev/FORMAL-DISPATCH.json",{"status":"PASS","result":selection["result"],
            "selection_sha256":identity(path),"jobs":jobs,"formal_scores_opened":False})
    return jobs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("dev","dispatch"))
    action=p.parse_args().action
    print("\n".join(dev() if action=="dev" else dispatch()))
