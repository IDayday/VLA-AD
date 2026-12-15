"""Paired comparisons of source-only heads under two actuator interventions."""
import argparse
import json
from pathlib import Path

import numpy as np

from pack_labels import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def bootstrap(sessions, series):
    unique, inverse=np.unique(sessions,return_inverse=True)
    n=np.bincount(inverse)
    sample=np.random.default_rng(20261202).integers(len(n),size=(4000,len(n)))
    totals=np.bincount(inverse,weights=series)
    draws=totals[sample].sum(1)/n[sample].sum(1)
    return {'mean':float(np.mean(series)), 'ci95':np.quantile(draws,[.025,.975]).tolist(),'recordings':len(n)}


def rank_metrics(source, target, original, predicted, margin):
    i,j=np.triu_indices(source.shape[1],1)
    a=source[:,i]-source[:,j];b=target[:,i]-target[:,j]
    before=original[:,i]-original[:,j];after=predicted[:,i]-predicted[:,j]
    observed=(original[:,i]>=0)&(original[:,j]>=0)&(predicted[:,i]>=0)&(predicted[:,j]>=0)
    strong=(np.abs(a)>margin)&(np.abs(b)>margin)
    changed=strong&(np.sign(a)!=np.sign(b))
    stable=strong&~changed
    stats={}
    for name,mask in [('flip',changed),('stable',stable),('all_margin',strong)]:
        valid=mask&observed
        accuracy=(np.sign(after)==np.sign(b))+.5*(after==0)
        stale=(np.sign(before)==np.sign(b))+.5*(before==0)
        stats[name]={'eligible':int(mask.sum()),'estimated':int(valid.sum()),
                     'accuracy':float(accuracy[valid].mean()) if valid.any() else None,
                     'stale_accuracy':float(stale[valid].mean()) if valid.any() else None}
    pred_flip=(np.sign(before)!=np.sign(after))
    evaluated=strong&observed
    hits=(pred_flip&changed&observed).sum();den=(pred_flip&evaluated).sum()
    stats['fraction_of_pairs_changing']=float(changed.sum()/strong.sum()) if strong.any() else None
    stats['predicted_flip_precision']=float(hits/den) if den else None
    stats['predicted_flip_recall']=float(hits/(changed&observed).sum()) if (changed&observed).any() else None
    return stats


def labels(directory):
    return np.load(directory/'token.npy'),np.load(directory/'candidate_ids.npy'),np.load(directory/'metrics.npy')[:,:,-1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--pred',type=Path,required=True);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=json.loads((ROOT/'configs/shift/dev-freeze.json').read_text());source=ROOT/'cache/clean_bank/v2.2-TUNE-dev'
    tokens,ids,y0=labels(source);corpus=ROOT/'cache/corpus-v1/TUNE';logs=dict(zip(np.load(corpus/'tokens.npy'),np.load(corpus/'logs.npy')))
    sessions=np.array([logs[t].rsplit('_',2)[0] for t in tokens]);row=np.arange(len(tokens))
    all_stats={};per_scene={'token':tokens,'session':sessions}
    for plant in ['slow-steering','slow-longitudinal']:
        ut,ui,y1=labels(ROOT/'cache/control_shift'/plant/'TUNE-dev')
        if not np.array_equal(ut,tokens) or not np.array_equal(ui,ids):raise ValueError('Population mismatch')
        mapping=np.load(ROOT/'evidence/remap-dev-v1'/f'{plant}.npz')['nearest_source_slot']
        plans={}
        for spec in lock['models']:
            name=spec['name'];source_pred=np.load(a.pred/f'{name}-default.npz');target_pred=np.load(a.pred/f'{name}-{plant}.npz')
            if any(not np.array_equal(z['token'],tokens) or not np.array_equal(z['candidate_ids'],ids) for z in (source_pred,target_pred)):
                raise ValueError('Prediction identities differ')
            source_choice=source_pred['selected_slot'];target_choice=target_pred['selected_slot']
            source_utility=y1[row,source_choice];target_utility=y1[row,target_choice]
            pred_src=source_pred['v2_estimate'];pred_dst=target_pred['v2_estimate'];valid=(pred_src>=0)&(pred_dst>=0)
            # Negative numbers above are the explicit sentinel for unrefined entries of shortlist-only heads.
            per_scene[f'{plant}/{name}/difference']=target_utility-source_utility
            changes={}
            for threshold in (0.,.02,.05):changes[str(threshold)]=rank_metrics(y0,y1,pred_src,pred_dst,threshold)
            gat=pred_src[row[:,None],mapping]
            mask=(gat>=0)&(pred_src>=0);delta=y1-y0
            plans[name]={'target_value_matched':float(target_utility.mean()),'target_value_stale':float(source_utility.mean()),
                         'matched_minus_stale':bootstrap(sessions,target_utility-source_utility),
                         'changed_decision_fraction':float((target_choice!=source_choice).mean()),
                         'native_best_in_menu':float(y1.max(1).mean()),'estimated_fraction':float(valid.mean()),
                         'counterfactual_mse_matched':float(np.mean(((pred_dst-pred_src-delta)[valid])**2)),
                         'counterfactual_mse_zero_on_same_mask':float(np.mean(delta[valid]**2)),
                         'source_inverse_mse':float(np.mean((gat[mask]-y1[mask])**2)),
                         'stale_mse_on_source_inverse_mask':float(np.mean((pred_src[mask]-y1[mask])**2)),
                         'pairwise':changes,'source_inverse_rank':rank_metrics(y0,y1,pred_src,gat,.02)}
            source_pred.close();target_pred.close()
        all_stats[plant]=plans
    np.savez_compressed(out/'scene-values.npz',**per_scene)
    atomic_json(out/'summary.json',{'panels':'TUNE dev, full plant changes including reference and human filter','native_score':'v2.2 single-scene noEC',
                'rows':len(tokens),'sessions':len(np.unique(sessions)),'plant_results':all_stats})
if __name__=='__main__':main()
