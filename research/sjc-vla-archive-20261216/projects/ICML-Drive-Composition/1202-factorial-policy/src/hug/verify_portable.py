"""Check the standalone numerical reproduction program from outside the task directory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/"logs/hug"
RUNS={
    "confirm48-b1":("paired-confirmation-cases.jsonl","confirmatory-summary.json",("ba_minus_bb","anchored_minus_bb","ba_minus_anchored")),
    "uncapped-ba16-a1":("stopping-rule-four-cells.jsonl","ba-stopping-rule-effects.json",("ba_minus_bb",)),
    "uncapped-bba16-a1":("paired-stopping-pace-cases.jsonl","pace-stopping-rule-effects.json",("bba_minus_bb","bba_minus_ba")),
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main(run):
    stem,summary,comparisons=RUNS[run]
    folder=ROOT/run
    table=folder/stem
    reference=folder/summary
    script=HERE/"reproduce_portable.py"
    pairs=[("full",k) for k in ("p95_abs_jerk_mps3","mean_speed_mps","collision_free","route_complete","route_completion")]+[
           ("paired-time","p95_abs_jerk_mps3"),("paired-time","mean_speed_mps"),("score","hdscore")]
    if run=="uncapped-ba16-a1":
        pairs.append(("four-time","p95_abs_jerk_mps3"))
    checked=[]
    for contrast in comparisons:
        for span,metric in pairs:
            cmd=[sys.executable,"-I","-B",str(script),str(table),"--span",span,"--metric",metric,"--contrast",contrast,"--verify-summary",str(reference)]
            result=json.loads(subprocess.run(cmd,cwd="/",check=True,capture_output=True,text=True).stdout)
            checked.append(dict(span=span,metric=metric,contrast=contrast,estimates=result["estimates"]))
    out=dict(table=stem,table_sha256=sha(table),scientific_summary=summary,scientific_summary_sha256=sha(reference),
        standalone_script_sha256=sha(script),checks=len(checked),rows=len(table.read_text().splitlines()),values=checked,
        method="Run public standalone NumPy script with python -I -B, cwd /, without the task package on sys.path. Match reconstruction counts, point estimates, sampling intervals and source-group intervals at absolute tolerance 1e-12.")
    target=folder/"portable-verification.json"
    temp=target.with_suffix(".tmp");temp.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n");temp.replace(target)
    print(f"{run}: {len(checked)} independent CLI checks on {out['rows']} rows")
if __name__=="__main__":
    main(sys.argv[1])
