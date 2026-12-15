"""Check the recorded travel corridor at the end of each head-on meeting."""
import argparse
import numpy as np,shapely
from common import *
from event_motion import actor_pose
from plan_expert import ego_boxes,footprints
from inventory import stats

def inspect(r):
    original=np.asarray(r['original_poses_local'])
    leader=next(a for a in r['actors'] if a['id']=='oncoming')
    obs=actor_pose(leader,np.arange(54,65)/10)
    bx=footprints(obs,*leader['size'][:2])
    ref=np.asarray(r['poses_local'])
    k=np.argmin(np.linalg.norm(original[:,:2]-ref[-1,:2],axis=1))
    remainder=ego_boxes(original[k:])
    # Static occupancy of any remaining point along the original driver's
    # polyline at each time, not a claim that no legal alternate route exists.
    distances=shapely.distance(bx[:,None],remainder[None,:]).min(1)
    v=np.linalg.norm(np.diff(obs[:,:2],axis=0),axis=1).sum()
    gap=float(shapely.distance(bx[-1],ego_boxes(ref[-1:])[0]))
    return dict(id=r['sample_id'],template=r['event']['road_feature'],end_stopped=stats(ref)['stopped'],
        original_path_occupied_at_end=bool(distances[-1]<.05),
        held_last_half_s=bool(np.max(distances[-6:])<.05),opponent_speed_last_second=float(v),end_gap=gap)
def main():
    p=argparse.ArgumentParser();p.add_argument('selection',type=Path);p.add_argument('receipt',type=Path);a=p.parse_args()
    rows=[inspect(r) for r in lines(a.selection) if r['event']['kind']=='C-7']
    stopped=[r for r in rows if r['end_stopped']]
    def brief(xs):
        return dict(n=len(xs),occupied_at_end=sum(r['original_path_occupied_at_end'] for r in xs),
          occupied_last_half_second=sum(r['held_last_half_s'] for r in xs),
          opposing_stationary=sum(r['opponent_speed_last_second']<.5 for r in xs),
          templates=Counter(r['template'] for r in xs),
          median_end_gap=float(np.median([r['end_gap'] for r in xs])) if xs else None)
    report=dict(all=brief(rows),stopped=brief(stopped),moving=brief([r for r in rows if not r['end_stopped']]))
    print(report);save_json(a.receipt,dict(report,items=rows))
if __name__=='__main__':main()
