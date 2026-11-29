"""Wait on one exact owned download and compare only after successful exit."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'operations/navhard_baseline_selection_20261125'
status=base/'official_v22_scene_archive_resume_v1/status/official_v22_scene_archive_resume.json'
archive=ROOT/'data/official_navhard_v22/navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz'
output=base/'OFFICIAL_V22_SCENE_ARCHIVE_COMPARISON.json'
expected_pid=1311964
assert not output.exists()
missing=0
while True:
    s=json.loads(status.read_text())
    assert s['pid']==expected_pid and s['name']=='official_v22_scene_archive_resume'
    if s['state']=='done':
        assert s['returncode']==0, f'archive download failed: {s}'
        assert archive.is_file()
        break
    assert s['state']=='running', f'unexpected download state: {s}'
    try: os.kill(expected_pid,0);missing=0
    except ProcessLookupError: missing+=1
    if missing>=4: raise RuntimeError('download handle missing and status did not reach terminal state')
    time.sleep(15)
subprocess.run([sys.executable,str(ROOT/'tools/compare_navhard_official_scene_archive.py'),
                '--archive',str(archive),'--output',str(output)],check=True)
