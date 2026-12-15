"""Compare the same four seeds and native objectives at two nested label volumes on the same held drives."""
import numpy as np
from pack_labels import atomic_json
from policy_credit_assess import ground,measure,actions,pair
from policy_credit_panel import BASE
from residual_panel import ROOT,read,sha
from scale_native_train import RECIPES,SEEDS


def main():
    t=ground('hold');scores={};provenance={}
    with np.load(BASE/'TRAIN/menu.npz') as z:q=z['base'][t['index']]
    for scale in ('small','full'):
        root=ROOT/f'runs/scale-native-{scale}-v1';source=ROOT/f'evidence/scale-native-{scale}-v1/selection.json'
        reg=read(source);provenance[scale]=sha(source);measured=read(source.parent/'hold.json')['results'];scores[scale]={}
        for mode in RECIPES:
            delta=[]
            for seed in SEEDS:
                d=root/f'{mode}-s{seed}';p=d/'evaluation.npz'
                if sha(p)!=read(d/'PASS.json')['pred_sha']:raise ValueError('Changed training predictions')
                with np.load(p) as z:
                    at={k:i for i,k in enumerate(z['index'])};ii=[at[k] for k in t['index']]
                    np.testing.assert_array_equal(t['token'],z['token'][ii]);delta.append(z['delta'][ii])
            for ensemble in (False,True):
                k=mode+('-ensemble' if ensemble else '')
                a=actions(q,np.stack(delta),reg['choices'][k]['alpha'],ensemble)
                m=measure(t,a);expected=measured[k]['v2']['arm']
                if abs(float(m['v2'].mean())-expected)>1e-7:raise ValueError('Native held readout mismatch')
                scores[scale][k]=m
    report={k:pair(v,scores['small'][k],t['session']) for k,v in scores['full'].items()}
    atomic_json(ROOT/'results/paired-native-label-scale-hold.json',{'status':'PASS','unique_fit_observations':[16384,63089],
              'same_source_count':96,'hold':len(q),'recordings':len(set(t['session'])),'seeds':list(SEEDS),
              'equal_optimizer_updates':True,'sources':provenance,'full_minus_small':report})
    print([(k,*[round(100*rep[x]['difference'],3) for x in ('v1','v2')]) for k,rep in report.items()],flush=True)


if __name__=='__main__':main()
