"""Independent allocation/formula recheck, never reads TEST quality."""
from b21_common_v1 import *
from fractions import Fraction
def main():
    p=ROOT/'BUDGET_REFERENCE_S0_V1.json';b=read(p);assert b['no_TEST_read']
    ledger=read(b['ledger']['path']);rows=ledger['rows'];total=0.
    assert len({r['task'] for r in rows})==len(rows)
    for r in rows:
        start=read(r['source_start']['path']);end=read(r['source_result']['path'])
        assert end['status']=='COMPLETE'
        dt=(datetime.datetime.fromisoformat(end['time'])-datetime.datetime.fromisoformat(start['time'])).total_seconds()
        cost=dt*len(start['allocation']['devices'])/3600
        assert abs(cost-r['allocated_GPU_hours'])<1e-9
        total+=cost
    assert abs(total-b['budget_GPU_hours'])<1e-9
    v=read(b['FLOPs']['path']);old=read(W/'1113-minimal_repair_workflow_cost_batch21/flops/PER_STAGE_FLOPS.json')['rows']
    for r in v['rows']:
        src=next(t for t in old if t['stage']==r['stage'] and t['group']==r['group'])
        for key in ['registered_matrix_attention_FLOPs','estimated_scalar_FLOPs']:
            expected=src[key] if src.get('actual_multiplier') is None else int(Fraction(src[key])*Fraction(r['actual_multiplier'])/Fraction(src['actual_multiplier']))
            assert expected==r[key]
    assert abs(sum(r['registered_matrix_attention_FLOPs']+r['estimated_scalar_FLOPs'] for r in v['rows'])/1e15-b['construction_PFLOPs'])<1e-9
    cfg=read(ROOT/'configs/REPAIR_S0_V1.json');wf=Path(cfg['workflow_root']);freeze=read(wf/'F_FROZEN_SELECTION.json')
    curves=[read(t['path']) for t in freeze['all_required_TUNE']]
    best=max(curves,key=lambda t:(t['ePDMS'],-t['epoch']))
    assert best['epoch']==freeze['epoch'] and best['ePDMS']==freeze['TUNE_ePDMS']
    assert datetime.datetime.fromisoformat(freeze['time'])<datetime.datetime.fromisoformat(b['time'])
    save(ROOT/'acceptance/COST_FREEZE_INDEPENDENT_V1.json',dict(status='PASS_B22_S0_COST_AND_TUNE_FREEZE_INDEPENDENT_RECHECK',
        time=stamp(),budget=ref(p),allocation_rows=len(rows),GPU_hours=total,PFLOPs=b['construction_PFLOPs'],
        full_TUNE_epoch=best['epoch'],no_TEST_read=True,old_cost_not_divided_by_five=True))
    print('B22_S0_COST_INDEPENDENT_PASS',total,flush=True)
if __name__=='__main__':main()
