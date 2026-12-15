"""On-policy real v2 conditional incoming+outgoing EC reward, original IL S0 neighbours."""
from cpt_common_v1 import *


def reward_init():
    setup('reward/' + str(os.getpid()), 'v2')
    sys.path.insert(0, str(B13 / 'code'))
    import b13_common
    b13_common.TASKROOT = ROOT
    import b13_v2_metric
    b13_v2_metric.initialize()


def reward_group(job):
    import b13_v2_metric
    row = job['row']
    assert row['domain'] == 'REAL' and row['v2_case']['population'] == 'TRAIN'
    result = b13_v2_metric.score(dict(case=row['v2_case'], records=[dict(arm=str(i), noise=0, trajectory=p) for i, p in enumerate(job['trajectories'])]))
    return [dict(score=v['selection_objective'] / 100., NC=v['components']['no_at_fault_collisions'],
                 conditional_own=v['conditional_ePDMS'], outgoing_change=v['outgoing_EC_score_change'],
                 baseline_own=v['baseline_ePDMS']) for v in result]
