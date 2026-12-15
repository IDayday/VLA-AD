"""Compact read-only view of the current, user-corrected IL/PDMS queue scope.

The existing minute watcher remains the sole background watcher. This helper
never changes queue state, creates outputs, or treats process exit as acceptance.
"""
from b13_common import *
import argparse


def optional(path):return read(path) if Path(path).exists() else None


def model_row(cfgpath):
    cfg=optional(cfgpath)
    if cfg is None:return dict(config_ready=False)
    wf=Path(cfg['workflow_root']);name=cfg['name'];run=wf/'runs'/name/'formal'
    scorer=optional(wf/'scorers'/name/'formal/COMPLETE.json')
    row=dict(K=cfg['K'],dose=cfg['lambda_fixed'],seed=cfg['seed'],
        A=(run/'COMPLETE.json').exists(),prediction=(wf/'predictions'/name/'formal/COMPLETE.json').exists(),
        scorer_complete=scorer is not None)
    active=[]
    for epoch in range(1,5):
        folder=run/f'epoch{epoch}'
        if not (folder/'COMPLETE.json').exists():
            live=optional(folder/'LIVE.json')
            if live:active.append(dict(epoch=epoch,step=live['step'],total=live['total'],loss=live['loss'],time=live['time']))
    if active:row['A_progress']=active[-1]
    if scorer:
        epoch=scorer['main_epoch'];evaluation=optional(wf/'scorers'/name/f'formal/epoch{epoch}/evaluation/TEST/COMPLETE.json')
        row['main_epoch']=epoch
        if evaluation:row['TEST_PDMS']=evaluation['PDMS']
    return row


def main():
    parser=argparse.ArgumentParser();parser.parse_args();now=datetime.datetime.now(datetime.timezone.utc)
    nodes=[]
    for pod in read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')['allowed_pods']:
        d=read(POOL/'nodes'/pod/'LIVE.json');nodes.append(dict(pod=pod,status=d['status'],task=d.get('task'),
            heartbeat_age_s=round((now-datetime.datetime.fromisoformat(d['time'])).total_seconds(),1)))
    rows=[];feedback=[]
    small=ROOT/'stage4_il_v1_clean';large=ROOT/'stage8_multi_experts/IL_v1/run_v1'
    for label in ['L1','L15','L2']:
        rows.append(model_row(ROOT/f'configs/IL_v1_clean/K8_{label}_S20261026.json'))
    for K in [16,32]:
        for label in ['L1','L15']:
            folder=large/f'library/K{K}/{label}'
            feedback.append(dict(K=K,dose_label=label,pools=len(list((folder/'full/pools').glob('*/COMPLETE.json'))),
                total_pools=16,merged=(folder/'merged/COMPLETE.json').exists()))
            rows.append(model_row(large/f'configs/K{K}_{label}_S20261026.json'))
    repeated=[]
    choice=optional(small/'workflow/K8_REPEAT_SELECTION_USER_V1.json')
    if choice:
        label={1.:'L1',1.5:'L15',2.:'L2'}[choice['dose']]
        repeated += [model_row(ROOT/f'configs/IL_v1_clean/K8_{label}_S{seed}.json') for seed in [20261027,20261028]]
    for K in [16,32]:
        choice=optional(large/f'workflow/EARLY_K{K}_REPEAT_SELECTION.json')
        if choice:
            label='L1' if choice['dose']==1. else 'L15'
            repeated += [model_row(large/f'configs/K{K}_{label}_S{seed}.json') for seed in [20261027,20261028]]
    milestones={}
    for label,path in [('K8first',small/'workflow/K8_FIRST_SEED_ACCEPTANCE_USER_V1.json'),
        ('K8final',small/'workflow/K8_FINAL_ACCEPTANCE_USER_V1.json'),
        ('large_first',large/'workflow/FIRST_SEED_ACCEPTANCE.json'),
        ('large_final',large/'workflow/FINAL_ACCEPTANCE.json'),
        ('full_grid',small/'workflow/USER_GRID_FINAL_ACCEPTANCE.json'),
        ('reporting_roles',small/'workflow/REPORTING_ROLES_ACCEPTANCE.json'),
        ('ILv1_highest_cost',ROOT/'stage8_multi_experts/IL_v1/deployment_highest_v3/ACCEPTANCE.json'),
        ('conditional_protocol',ROOT/'stage9_il_pdms_ablations/PROTOCOL.json'),
        ('conditional_not_triggered',ROOT/'stage9_il_pdms_ablations/CONDITIONAL_CLOSEOUT.json')]:
        d=optional(path);milestones[label]=d['status'] if d else None
    print(json.dumps(dict(time=stamp(),nodes=nodes,full_feedback=feedback,first_models=rows,
        repeated_models=repeated,milestones=milestones),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
