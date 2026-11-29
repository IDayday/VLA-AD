"""Wait for the single owned download and compare original logs exactly once."""
import json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];B=R/'operations/navhard_baseline_selection_20261125';A=B/'official_test_logs_acquisition_20261125';status=A/'status/official_test_logs_acquire.json';out=B/'OFFICIAL_TEST_LOG_ARCHIVE_COMPARISON.json'
while True:
 try:j=json.loads(status.read_text())
 except (FileNotFoundError,json.JSONDecodeError):time.sleep(10);continue
 if j['state'] in ('done','failed'):
  assert j['state']=='done' and j.get('returncode')==0 and j.get('alive') is False, 'download failed: inspect preserved outputs'
  break
 assert j['state']=='running';time.sleep(10)
assert not out.exists()
subprocess.run(['/root/miniconda3/envs/navsim/bin/python',str(R/'tools/compare_official_test_logs_archive.py'),'--archive',str(R/'data/official_openscene_test/openscene_metadata_test.tgz'),'--local','/mnt/navsim/test_navsim_logs/test','--observations',str(B/'full_input_export/observations/observations.json'),'--output',str(out)],check=True)
