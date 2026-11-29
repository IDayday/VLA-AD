"""Apply HUGSIM's published kinematic limits to both agents' probe states."""
import json
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parents[1]
src=R/'operations/hugsim_recorded_route_interaction_smooth_v2_20261125/results/summary.json'
dest=R/'operations/hugsim_recorded_route_interaction_smooth_v2_20261125/KINEMATIC_AUDIT.json'
d=json.loads(src.read_text());assert d['status']=='screened' and d['test_data_used'] is False
limits={'min_lon_accel_mps2':-4.05,'max_lon_accel_mps2':2.40,'max_abs_lon_jerk_mps3':8.37,'max_abs_yaw_rate_rps':.95}
report={'status':'completed_audit','source':str(src),'limits':limits,
        'limits_source':str(R/'repos/HUGSIM/sim/utils/score_calculator.py'),
        'scope':'discrete state proxy diagnostics at 0.1s, before rendering; not official HUGSIM benchmark',
        'branches':{}}
for branch,rows in d['states'].items():
    assert len(rows)==41 and all(abs(r['time']-.1*r['step'])<1e-9 for r in rows)
    item={'coarse_collision_gate_passed':all(r['coarse_collision_gate'] for r in rows),
          'max_source_time_error_s':max(r['source_time_error_s'] for r in rows),'agents':{}}
    for actor in ('ego','follower'):
        a=np.asarray([r[actor] for r in rows],dtype=float);assert a.shape==(41,4) and np.isfinite(a).all()
        acceleration=np.diff(a[:,3])/.1;jerk=np.diff(acceleration)/.1;rate=np.diff(np.unwrap(a[:,2]))/.1
        flags={'nonnegative_speed':bool((a[:,3]>=0).all()),
               'longitudinal_acceleration':bool((acceleration>=limits['min_lon_accel_mps2']-1e-6).all() and (acceleration<=limits['max_lon_accel_mps2']+1e-6).all()),
               'longitudinal_jerk':bool((np.abs(jerk)<=limits['max_abs_lon_jerk_mps3']+1e-6).all()),
               'yaw_rate':bool((np.abs(rate)<=limits['max_abs_yaw_rate_rps']+1e-6).all())}
        item['agents'][actor]={'minimum_speed_mps':float(a[:,3].min()),'maximum_speed_mps':float(a[:,3].max()),
          'minimum_acceleration_mps2':float(acceleration.min()),'maximum_acceleration_mps2':float(acceleration.max()),
          'max_abs_jerk_mps3':float(np.abs(jerk).max()),'max_abs_yaw_rate_rps':float(np.abs(rate).max()),
          'checks':flags,'passed':all(flags.values())}
    item['pre_render_gate_passed']=item['coarse_collision_gate_passed'] and item['max_source_time_error_s']<.055 and all(x['passed'] for x in item['agents'].values())
    report['branches'][branch]=item
with dest.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(report))
