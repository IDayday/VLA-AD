"""Reuse audited real v2 conditional reward; initialize under this task only."""
from vp_common_v2 import *
def reward_init():
    setup('reward/'+str(os.getpid()),'v2');sys.path.insert(0,str(B13/'code'))
    import b13_common;b13_common.TASKROOT=ROOT
    import b13_v2_metric;b13_v2_metric.initialize()
def reward_group(job):
    import b13_v2_metric
    row=job['row'];plans=job['trajectories']
    scored=b13_v2_metric.score(dict(case=row['v2_case'],records=[dict(arm=str(i),noise=0,trajectory=p) for i,p in enumerate(plans)]))
    return [dict(score=d['selection_objective']/100.,NC=d['components']['no_at_fault_collisions']) for d in scored]
