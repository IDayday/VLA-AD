"""Wait for exact M0 inference and data audit, then run local official scoring."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'operations/navhard_baseline_selection_20261125'
infer=base/'m0_navhard_full_v1/status/m0_navhard_remaining.json'
audit_status=base/'v22_archive_compare_watch_resume_v1/status/v22_archive_compare_watch_resume.json'
audit=base/'OFFICIAL_V22_SCENE_ARCHIVE_COMPARISON.json'
source=base/'full_input_export/observations/observations.json'
cache=base/'full_official_metric_cache_bounded/cache'
probe=base/'m0_throughput_probe/predictions/summary.json'
full=base/'m0_navhard_full_v1/predictions/summary.json'
out=base/'m0_official_local_inputs'
score=base/'m0_official_local_score'
assert not out.exists() and not score.exists()
while True:
    m=json.loads(infer.read_text());a=json.loads(audit_status.read_text())
    assert m['pid']==252513 and m['name']=='m0_navhard_remaining'
    assert a['name']=='v22_archive_compare_watch_resume'
    for state in (m,a):
        assert state['state'] in ('running','done'), f'unexpected status {state}'
        if state['state']=='done': assert state['returncode']==0, f'prerequisite failed: {state}'
    if m['state']=='done' and a['state']=='done': break
    time.sleep(15)
report=json.loads(audit.read_text());assert report['status']=='passed'
scene=report['summary']['synthetic_scene_pickles']
assert scene['official_members']==scene['equal']==5462
assert scene['different']==scene['missing_local']==scene['extra_local']==0
for path in (probe,full):
    d=json.loads(path.read_text())
    assert d['status']=='passed' and not d['uses_test_for_training'] and d['optimizer_updates']==0
subprocess.run([sys.executable,str(ROOT/'tools/assemble_navhard_official_inputs.py'),
                '--observations',str(source),'--predictions',str(probe),str(full),'--cache',str(cache),
                '--output',str(out),'--model-variant',
                'DriveVLA-M0 Base with native trajectory output compatibility adapter'],check=True)
subprocess.run([str(ROOT/'tools/run_navhard_official_score.sh'),str(out),str(cache),str(score),
                'drivevla_m0_navhard_v2'],check=True)
print(json.dumps({'status':'passed','scope':'local NavHard baseline selection','score':str(score),
                  'limitation':'scene files match official v2.2; sensor and original test log byte provenance remains independently unverified'}),flush=True)
