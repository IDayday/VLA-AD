"""Fixed-Q8 read-only TRAIN/TUNE truth substitutions, never ordinary model results."""
from s215_common_v1 import *
import numpy as np
EXTRA=ROOT/'S218_v2_component_alignment'
def main():
    setup('S218_privileged','metric');baseline=read(B16/'resources/NEW_BASELINE.json');meta=read(NV/'resources/DATA.json')
    label=read(EXTRA/'labels_v2/merged/COMPLETE.json');extra=np.load(label['mean5'],mmap_mode='r');mask=np.load(label['mean5_valid'],mmap_mode='r')
    const=np.array([1.,label['priors'][1]['raw_TRAIN_mean']],np.float64)
    froot=Path(baseline['scorer']['path']).parents[1];fb=read(baseline['feedback']['path'])
    terms=np.load(fb['arrays']['terms'],mmap_mode='r');edges=np.load(fb['arrays']['edge'],mmap_mode='r');prev=np.load(fb['previous'])
    conditional=np.load(fb['arrays']['conditional_marginal'],mmap_mode='r').mean(2)
    sys.path.insert(0,str(B16/'frozen/train_v1'));from b13_v2_policy_math import compose
    results=[]
    for pop in ['TRAIN','TUNE']:
        source=froot/f'epoch{baseline["epoch"]}/evaluation'/pop/'COMPLETE.json';record=read(source);z=np.load(record['result']['path'])
        ix=z['indices'];assert np.array_equal(ix,np.asarray(meta['indices'][pop]));p=1/(1+np.exp(-z['component_logits'].astype(float)))
        yy=np.asarray(extra[ix]);mm=np.asarray(mask[ix]);lookup={int(i):j for j,i in enumerate(ix)}
        previous=np.asarray([lookup.get(int(prev[i]),-1) for i in ix]);t=np.asarray(terms[ix]);edge=np.asarray(edges[ix])
        truth=conditional[ix];base=z['Base_per_noise'];main=z['selected_per_noise'];constant_value=None;rows=[]
        for name,use_tlc,use_lk in [('constants',False,False),('true_TLC',True,False),('true_LK',False,True),('true_both',True,True)]:
            e=np.broadcast_to(const,(len(ix),33,2)).copy()
            if use_tlc:e[...,0]=np.where(mm[...,0],yy[...,0],const[0])
            if use_lk:e[...,1]=np.where(mm[...,1],yy[...,1],const[1])
            score=p[...,0]*p[...,1]*p[...,4]*e[...,0]*(5*p[...,3]+5*p[...,2]+2*e[...,1]+2*p[...,5])/14
            choice=score.argmax(1);values=compose(t,edge,previous,choice)
            if constant_value is None:constant_value=values.copy()
            selected=truth[np.arange(len(ix)),choice];main_selected=truth[np.arange(len(ix)),z['choice']]
            path=EXTRA/'privileged_v1'/pop/(name+'.npz');path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists()
            np.savez(path,indices=ix,choice=choice,selected_per_noise=values)
            rows.append(dict(diagnostic=name,ordinary=False,privileged=True,ePDMS=float(values.mean()),
                delta_main=float((values-main).mean()),delta_constants=float((values-constant_value).mean()),
                delta_Base=float((values-base).mean()),changed_choices=int((choice!=z['choice']).sum()),
                conditional_regret=float((truth.max(1)-selected).mean()),
                corrected_conditional_loss=float((selected-main_selected).mean()),arrays=ref(path),
                missing_truth_fallback_is_explicit_constant=True,score_dtype='float64',six_head_predictions_fixed=True))
        results.append(dict(population=pop,scenes=len(ix),reference_main_ePDMS=record['ePDMS'],rows=rows,
            source=ref(source),missing_labels=int((~mm).sum()),candidate_variation_scenes=[int((np.ptp(yy[mm[...,h].all(1),:,h],axis=1)>0).sum()) for h in range(2)]))
    save(EXTRA/'PRIVILEGED_DIAGNOSTICS_V1.json',dict(status='PASS_S218_FIXED_Q8_TRAIN_TUNE_PRIVILEGED_SUBSTITUTIONS',
        populations=results,TRAIN_only_constants=const.tolist(),TEST_not_read=True,
        no_new_training_config=True,not_theoretical_upper_bound=True,not_formal_fifth_row=True,
        labels=ref(EXTRA/'labels_v2/merged/COMPLETE.json'),baseline=ref(B16/'resources/NEW_BASELINE.json')))
    print('S218_PRIVILEGED_DIAGNOSTIC_READY',[(p['population'],[(r['diagnostic'],r['ePDMS']) for r in p['rows']]) for p in results],flush=True)
if __name__=='__main__':main()
