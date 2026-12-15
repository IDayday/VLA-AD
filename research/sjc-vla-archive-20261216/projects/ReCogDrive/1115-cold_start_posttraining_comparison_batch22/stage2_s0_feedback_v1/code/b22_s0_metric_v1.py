"""Only S0 conditional labels; retain G1 fixed-original-IL incoming and outgoing EC."""
from b21_common_v1 import *


def initialize():
    from b21_native_setup_v1 import native_setup
    native_setup('S0_conditional_scorer/'+str(os.getpid()),'v2')
    import b13_v2_fast_score as fast
    fast.initialize()


def score_bundle(job):
    import b13_v2_metric as metric
    row=job['case'];assert row['population']=='TRAIN'
    assert all(r['noise']==0 for r in job['records'])
    folder=job.get('baseline_root',row.get('baseline_root'))
    assert folder
    engineering=bool(job.get('engineering_reference_S0',False))
    expected=W/'1113-minimal_repair_workflow_cost_batch21/shared_prefix/Base_scoring_v3' if engineering else ROOT/'shared_prefix/Base_S0/formal'
    assert Path(folder).resolve()==expected.resolve()
    metric.SCORER.begin(('TRAIN',row['token']))
    result=metric.score(dict(job,include_policy=True))
    baseline=metric.raw('TRAIN',row['token'],folder)
    previous=metric.raw('TRAIN',row['previous'],folder) if row.get('previous') else None
    if not engineering:assert len(baseline)==1 and (previous is None or len(previous)==1)
    # Old S0 alone is permitted only for the finite engineering comparison.
    value=metric.policy_record(baseline[0]);value['conditional_ePDMS']=metric.final(baseline[0],metric.ec(baseline[0],previous[0]) if previous else float('nan'))
    return dict(records=result,Base=[value])
