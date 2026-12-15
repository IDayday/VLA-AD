"""Review committed real feedback, separately from A/F training reviews.

Only task-local receipts are written. Original task code and output stay frozen.
Late reviews are explicitly retrospective, never called five-minute checks.
"""
from pathlib import Path
import datetime,json,time
import numpy as np
from comprehensive_data_v1 import ROOT,B16,read,ref

POOL=Path('/mnt/workspace/compute-pool/pools/main')
OUT=ROOT/'resources/static_feedback_content_reviews_v1'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cases=read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path'])['cases']
    while True:
        complete=0
        for index in range(12):
            slug=f'static{index:02d}';target=OUT/(slug+'.json')
            if target.exists():complete+=1;continue
            cp=ROOT/'configs'/(slug+'.json')
            if not cp.exists():continue
            cfg=read(cp);lp=Path(cfg['ablation_library']['path']);lib=read(lp)
            starts=[]
            for part in range(16):
                p=POOL/'claims'/f'b16_s2_{slug}_feedback_p{part:02d}_v1/STARTED.json'
                if p.exists():starts.append(read(p)['time'])
            if not starts:continue
            began=min(starts);elapsed=time.time()-datetime.datetime.fromisoformat(began).timestamp()
            if elapsed<300:continue
            folder=B16/'feedback'/lib['branch']/lib['variant']/f'K{lib["K"]}/formal/cases'
            with np.load(lib['artifact']['path']) as z:unit=z['delta'].copy()
            checks=[]
            for case_index in range(128):
                case=cases[case_index];p=folder/case['token']/'COMPLETE.json'
                if not p.exists():continue
                d=read(p)
                assert d['index']==case_index and d['token']==case['token']
                assert d['library']==ref(lp) and d['K']==lib['K'] and d['doses']==[1.]
                assert ref(d['arrays']['path'])==d['arrays']
                with np.load(d['arrays']['path']) as z:
                    assert z['trajectories'].shape==(1,lib['K']+1,5,8,3)
                    assert np.array_equal(z['delta'][0],unit)
                    assert z['states'].dtype==np.float64
                    assert all(np.isfinite(z[k]).all() for k in z.files)
                    assert abs(z['conditional_own'][0,0]-case['base_own']).max()<1e-8
                    assert z['components'].min()>=-1e-8 and z['components'].max()<=1+1e-8
                checks.append(dict(index=case_index,token=case['token'],source=ref(p),
                    all_candidates_and_five_noises=True,physical_deltas_exact=True,
                    Base_true_scores_exact=True,simulation_states_float64=True))
                if len(checks)==3:break
            assert len(checks)==3 or elapsed<900,(slug,'No three committed outputs',elapsed)
            if len(checks)<3:continue
            timing='five_to_ten_minutes' if elapsed<=600 else 'retrospective_late_content_review'
            row=dict(status='PASS_STATIC_FORMAL_FEEDBACK_CONTENT_REVIEW',
                time=datetime.datetime.now(datetime.timezone.utc).isoformat(),slug=slug,
                library=ref(lp),config=ref(cp),first_formal_start=began,
                seconds_since_first_formal_start=elapsed,review_timing=timing,checks=checks,
                prior_monitors_reviewed_A_and_F_not_this_feedback_stage=True,
                no_queue_or_worker_change=True,not_full_population_acceptance=True)
            with target.open('x') as f:json.dump(row,f,ensure_ascii=False,indent=2);f.write('\n')
            complete+=1
            print(json.dumps(dict(event='STATIC_FORMAL_FEEDBACK_CONTENT_REVIEW',
                slug=slug,timing=timing,elapsed_seconds=elapsed,receipt=str(target))),flush=True)
        if complete==12:
            result=dict(status='PASS_ALL_TWELVE_STATIC_FEEDBACK_CONTENT_REVIEWS',
                reviews=[ref(OUT/f'static{i:02d}.json') for i in range(12)],
                late_reviews_explicitly_retrospective=True)
            with (OUT/'COMPLETE.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
            print('ALL_TWELVE_STATIC_FEEDBACK_CONTENT_REVIEWS_DONE',flush=True);return
        time.sleep(60)

if __name__=='__main__':main()
