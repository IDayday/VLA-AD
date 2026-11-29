"""Queue a bounded, one-shot official sensor provenance comparison."""
import json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];B=R/'operations/navhard_baseline_selection_20261125';run=B/'official_current_sensors_queued_20261125'
prerequisites=[B/'official_test_logs_acquisition_20261125/status/official_test_logs_acquire.json',R/'operations/streetworld_asset_calibration_20261125/status/streetworld_scene71_acquire.json']
while True:
 ready=True
 for path in prerequisites:
  try:status=json.loads(path.read_text())
  except (FileNotFoundError,json.JSONDecodeError):ready=False;continue
  if status.get('state') not in ('done','failed'):ready=False
  else:assert status.get('alive') is False and status.get('returncode') is not None
 if ready:break
 time.sleep(30)
print('Prerequisite small downloads are terminal; starting queued official current-sensor archive.',flush=True)
subprocess.run(['/root/miniconda3/envs/navsim/bin/python',str(R/'tools/acquire_assets_ranges_2_retry10.py'),str(run/'asset_manifest.json')],check=True)
out=B/'OFFICIAL_CURRENT_SENSOR_ARCHIVE_COMPARISON.json';assert not out.exists()
subprocess.run(['/root/miniconda3/envs/navsim/bin/python',str(R/'tools/compare_official_navhard_current_sensors.py'),'--archive',str(R/'data/official_navhard_v22/navsim_v2.2_navhard_two_stage_curr_sensors.tar.gz'),'--observations',str(B/'full_input_export/observations/observations.json'),'--sensor-root','/mnt/navsim/navhard_two_stage/sensor_blobs','--output',str(out)],check=True)
