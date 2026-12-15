"""Hide published frames and compare recovery against retained OpenScene metadata."""
import sys, json, pickle, sqlite3
from pathlib import Path
import numpy as np
sys.path[:0]=['stage/tools','stage/runtime/geometry','code']
from catalog import write
from nuplan_frame import recover_frame

log='2021.06.03.12.02.06_veh-35_00233_00609'
paths=json.load(open('receipts/logs.json'))[log]
data=pickle.load(open(paths['meta'],'rb'))
db=sqlite3.connect(Path(paths['db']).as_uri()+'?mode=ro&immutable=1',uri=True)
stats=dict(log=log,frames=0,boxes=0,traffic_lights=0,error={},lights_disagreements=0,different_command=0)
def compare(name,lhs,rhs):
    delta=np.asarray(lhs)-np.asarray(rhs)
    if name=='yaw':delta=np.arctan2(np.sin(delta),np.cos(delta))
    stats['error'][name]=max(stats['error'].get(name,0),float(np.max(np.abs(delta),initial=0)))
for idx in sorted(set(range(1,len(data)-1,17))|{63,64,222,223,232,233,602,603,715,716}):
    item=data[idx]
    src={r['timestamp']:r for r in data if item is not r}
    x=recover_frame(db,item['token'],src,sorted(src))
    assert all(x[k]==item[k] for k in ['timestamp','scene_token','scene_name','roadblock_ids','vehicle_name','log_token'])
    stats['traffic_lights']+=len(item['traffic_lights'])
    stats['lights_disagreements']+=int(sorted(x['traffic_lights'])!=sorted(item['traffic_lights']))
    stats['different_command']+=int(not np.array_equal(x['driving_command'],item['driving_command']))
    for key in ('can_bus','ego_dynamic_state','ego2global','lidar2global'):
        compare(key,x[key],item[key])
    a=x['anns'];b=item['anns']
    idxs=[a['instance_tokens'].index(t) for t in b['instance_tokens']]
    assert len(idxs)==len(a['instance_tokens'])
    assert [a['track_tokens'][i] for i in idxs]==b['track_tokens'] and np.array_equal(a['gt_names'][idxs],b['gt_names'])
    compare('velocity',a['gt_velocity_3d'][idxs],b['gt_velocity_3d'])
    compare('box',a['gt_boxes'][idxs,:6],b['gt_boxes'][:,:6])
    compare('yaw',a['gt_boxes'][idxs,6],b['gt_boxes'][:,6])
    stats['boxes']+=len(idxs);stats['frames']+=1
print(stats)
write('receipts/diagnoses/recovery-test.json',stats)
assert max(stats['error'].values())<1e-5 and not stats['lights_disagreements']
