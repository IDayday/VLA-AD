"""Check the released, portable evidence against the headline scientific receipts."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
portable=root/"delivery/replication"
outcomes=portable/"outcomes"
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
report={}

def output(script,*args):
    return subprocess.check_output([sys.executable,"-B",str(portable/script),*args],cwd=portable,env=env,text=True)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

manifest=json.loads((outcomes/"SHA256.json").read_bytes())
for filename,digest in manifest.items():
    assert sha(outcomes/filename)==digest
report["checked_outcome_files"]=len(manifest)
scores={}
for name,value,n in (
    ("qwen_navtest_v1",90.393,12146),("qwen_navtest_v2",89.968,12146),
    ("qwen_navhard_v2",33.021,225),("qwen_tune_v2",93.64,17475),
    ("recog_cached_navtest_v1",90.033,12146),("recog_cached_navtest_v2",86.261,12146),
    ("recog_camera_navtest_v1",90.144,12146),("recog_camera_navtest_v2",86.333,12146)):
    check=json.loads(output("summarize_scores.py",name))
    assert check["units"]==n and abs(check["policy"]-value)<.006,(name,check)
    scores[name]=check
report["reaggregated_scores"]=scores
for version,expected in [(1,11373),(2,11118)]:
    factors=json.loads(output("factorial.py","--version",str(version)))
    assert factors["both_supported"]==expected
    report["factorial_v"+str(version)]=factors
report["learned_timing_refits"]=output("refit_bias.py").splitlines()
n_episodes=0
for table in ("hugsim","hugsim_confirmation","hugsim_native_repeat","hugsim_no_wall_limit","hugsim_rankmatched_additions"):
    with gzip.open(outcomes/(table+".csv.gz"),"rt") as stream:
        n_episodes+=sum(1 for _ in csv.DictReader(stream))
assert n_episodes==json.loads((root/"results/hug/closed-loop-evidence.json").read_bytes())["verified_episodes"]
report["reported_episodes"]=n_episodes
for name in ("qwen-navtest-pairs","recog-camera-navtest-pairs"):
    assert sha(portable/(name+".npz"))==json.loads((portable/(name+".json")).read_bytes())["filesha256"]
groups={"confirmation":"confirm48-b1","whole-clock-stopping-rule":"uncapped-ba16-a1","pace-stopping-rule":"uncapped-bba16-a1"}
audit=0
for name,run in groups.items():
    original=json.loads((root/"logs/hug"/run/"portable-verification.json").read_bytes())
    assert sha(portable/"hugsim-portable"/(name+".jsonl"))==original["table_sha256"]
    assert sha(portable/"hugsim-portable"/(name+".json"))==original["scientific_summary_sha256"]
    audit+=original["checks"]
report["portable_hug_comparisons_verified_by_panel_runners"]=audit
revision=root/"logs/hug/rankmatched-bab16-v1/rankmatched-portable-verification.json"
r=json.loads(revision.read_bytes())
report["rankmatched_factorial_checks"]={"metric_and_span_combinations":r["checks"],"contrasts_each":r["contrasts_per_check"]}
result=output("hugsim-portable/reproduce_rankmatched.py","hugsim-portable/rankmatched-four-cells.jsonl","--span","four_way_common_prefix","--metric","p95_abs_jerk_mps3","--verify-summary","hugsim-portable/rankmatched-factorial.json")
report["rankmatched_factorial_example"]=json.loads(result)
report["status"]="accepted"
(root/"delivery/replication-verification.json").write_text(json.dumps(report,indent=2)+"\n")
print(len(scores),"paired score tables;",n_episodes,"episodes;",audit,"portable closed-loop comparisons")
