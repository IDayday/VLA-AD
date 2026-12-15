"""Local scientific early checks; no additional queue/cloud status queries."""
from b19_common import *

def main():
    import numpy as np,math
    manifests={b:read(branch_root(b)/'resources/FEEDBACK_CASES.json') for b in BRANCHES}
    print('B19_LOCAL_SCIENTIFIC_MONITOR_ACTIVE',os.getpid(),flush=True)
    while True:
        for branch in BRANCHES:
            root=branch_root(branch);dest=root/'acceptance/EARLY_FORMAL_FEEDBACK_V1.json'
            launches=root/'feedback/K32/formal/launches'
            starts=list(launches.glob('*')) if launches.exists() else []
            if starts and not dest.exists() and time.time()-min(p.stat().st_mtime for p in starts)>=300:
                rows=[];m=manifests[branch]
                for i in m['teacher32'][:8]:
                    c=m['cases'][i];path=root/'feedback/K32/formal/cases'/c['token']/'COMPLETE.json'
                    if not path.exists():continue
                    d=read(path);assert d['library']==ref(root/'library/COMPLETE.json') and d['K']==32 and d['teacher32']
                    with np.load(d['arrays']['path']) as z:
                        assert z['states'].dtype==np.float64 and z['trajectories'].shape==(1,33,5,8,3)
                        assert all(np.isfinite(z[k]).all() for k in z.files)
                        assert np.max(abs(z['conditional_own'][0,0]-c['base_own']))<1e-8
                        assert z['components'].min()>=-1e-8 and z['components'].max()<=1+1e-8
                        assert z['teacher_final'].shape==(1,33,8,3)
                    rows.append(dict(index=i,record=ref(path)))
                assert rows,'No inspected real output after 5 minutes: inspect worker/scoring logs'
                save(dest,dict(status='PASS_B19_EARLY_FORMAL_FEEDBACK_CONTENT',branch=branch,rows=rows,
                     all_33_candidates_and5noises=True,own_Base_scores_match=True,no_additional_public_polling=True))
                print('B19_SCIENTIFIC_MILESTONE',branch,'formal_feedback_early_content',len(rows),flush=True)
            cfg=read(ROOT/f'configs/{branch}_K32_L1_S20261027.json');run=root/'workflow/runs'/cfg['name']/'formal'
            dest=root/'acceptance/EARLY_A3_FORMAL_V1.json';p=run/'epoch1/LIVE.json'
            if p.exists() and not dest.exists() and (time.time()-run.stat().st_mtime>=300 or (run/'COMPLETE.json').exists()):
                d=read(p);assert d['calls']==3 and math.isfinite(d['loss']) and math.isfinite(d['gradient']) and d['step']>0
                save(dest,dict(status='PASS_B19_EARLY_FORMAL_A3_LEARNING',branch=branch,first_epoch=d))
                print('B19_SCIENTIFIC_MILESTONE',branch,'A3_learning_finite',d['step'],d['loss'],flush=True)
        if all((branch_root(b)/'acceptance/FULL_RESULTS_V1.json').exists() for b in BRANCHES):
            print('B19_SCIENTIFIC_MONITOR_FINISHED',flush=True);return
        time.sleep(30)

if __name__=='__main__':main()
