"""Independent finite-grid TUNE quality ranking audit. No training, new candidate or TEST."""
from b22_common_v1 import *
import numpy as np

def main():
    panel=read(ROOT/'manifests/LR_TUNE_PANEL_V1.json')['indices'];assert len(panel)==4831
    for group in GROUPS:
        selection=ROOT/'selection'/group/'LR_SELECTION_V1.json';out=ROOT/'acceptance'/group/'LR_SELECTION_INDEPENDENT_V1.json'
        if not selection.exists() or out.exists():continue
        d=read(selection);assert not d['selection_reads_TEST'] and d['pilot_weight_not_formal_initialization'] and d['search_cost_not_part_of_199_94_GPUh_budget']
        grid=[3e-6,1e-5,3e-5] if 'SFT' in group else [1e-5,3e-5,1e-4]
        updates=[1341,2682] if 'SFT' in group else [336,672]
        assert len(d['rows'])==6 and {(r['LR'],r['update']) for r in d['rows']}=={(lr,u) for lr in grid for u in updates}
        checked=[]
        for row in d['rows']:
            assert sha(row['score']['path'])==row['score']['sha256'];r=read(row['score']['path'])
            assert r['scenes']==4831 and r['all_policy_neighbors_from_same_checkpoint_and_noise']
            assert sha(r['scores']['path'])==r['scores']['sha256'];z=np.load(r['scores']['path'])
            assert z['indices'].tolist()==panel and z['scores'].shape==(4831,5) and np.isfinite(z['scores']).all()
            mean=float(z['scores'].mean());assert abs(mean-row['ePDMS'])<1e-9 and abs(mean-r['mean_ePDMS'])<1e-9
            cfg=read(ROOT/'configs'/group/(row['trial']+'.json'));assert cfg['initial_lr']==row['LR'] and cfg['seed']==20261027
            checked.append(dict(LR=row['LR'],update=row['update'],ePDMS=mean,score=row['score']))
        selected=min(d['rows'],key=lambda r:(-r['ePDMS'],r['LR'],r['update']));assert selected==d['selected']
        save(out,dict(status='PASS_INDEPENDENT_FIXED_PANEL_SIX_POINT_LR_SELECTION',time=stamp(),group=group,
            rows=checked,selected=d['selected'],panel=ref(ROOT/'manifests/LR_TUNE_PANEL_V1.json'),source=ref(selection),
            quality_not_gradient_or_throughput_selected=True,all_six_points_checked=True,no_TEST_read=True,
            formal_must_restart_original_IL=True,not_a_formal_course_quality_or_stop_claim=True))
        print('SIX_POINT_LR_QUALITY_CHOICE_INDEPENDENT_PASS',group,selected['LR'],selected['update'],flush=True)

if __name__=='__main__':main()
