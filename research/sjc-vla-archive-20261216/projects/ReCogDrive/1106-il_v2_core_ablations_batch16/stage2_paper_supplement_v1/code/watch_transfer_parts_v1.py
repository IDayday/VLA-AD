"""Emit independently checked transfer results without waiting for other benchmarks."""
from pathlib import Path
import datetime,json,os,time
import numpy as np
from comprehensive_data_v1 import ROOT,B16,read,ref

def main():
    targets=[(ROOT/f'S208_transfers/S{s}','IL') for s in [20261026,20261028]]
    targets.append((B16/'extra_RL_K32_transfer_v1','RL'))
    folder=ROOT/'resources/transfer_phase_reviews';folder.mkdir(exist_ok=True)
    while True:
        completed=0
        for root,family in targets:
            for kind in ['NAVHARD','HUGSIM']:
                output=folder/(root.name+'_'+kind+'_V1.json')
                if output.exists():completed+=1;continue
                path=root/'resources'/(kind+'_ACCEPTANCE.json')
                if not path.exists():continue
                d=read(path);assert d['status'].startswith('PASS')
                if kind=='NAVHARD':
                    source=d
                    while source['status']=='PASS_FINAL_K32_NAVHARD_IDENTITY_REUSE':source=read(source['source']['path'])
                    assert ref(source['group_result']['path'])==source['group_result']
                    a=np.load(source['group_result']['path'])
                    assert a['selected'].shape==a['Base'].shape==(5,225)
                    assert abs(float(a['selected'].mean())-d['ePDMS'])<1e-9
                    assert abs(float(a['Base'].mean())-d[family+'_Base_ePDMS'])<1e-9
                    values=dict(ePDMS=d['ePDMS'],Base=d[family+'_Base_ePDMS'],delta=d['delta'],
                                per_noise=a['selected'].mean(1).tolist())
                else:
                    assert d['episodes']==4360 and ref(d['arrays']['path'])==d['arrays']
                    a=np.load(d['arrays']['path'])
                    for row in d['summary']:
                        v=a[row['controller']+'__REPAIR'];assert v.shape==(436,5,7)
                        assert abs(float(v[:,:,6].mean())*100-row['HDscore_times100'])<1e-9
                    values=dict(summary=d['summary'],unit='HDscore x100, not ePDMS')
                result=dict(status='PASS_READONLY_FROZEN_TRANSFER_PART_REVIEW',
                    time=datetime.datetime.now(datetime.timezone.utc).isoformat(),root=str(root),
                    family=family,benchmark=kind,source=ref(path),values=values,
                    no_training_or_model_selection=True)
                with output.open('x') as f:json.dump(result,f,indent=2)
                print(json.dumps(dict(event='FROZEN_TRANSFER_PART_ACCEPTED',**result)),flush=True)
                completed+=1
        if completed==6:return
        time.sleep(60)

if __name__=='__main__':main()
