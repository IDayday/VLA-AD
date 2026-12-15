"""Regenerate the recording-matched comparison from the already accepted held outcomes."""

import numpy as np

from post_interpolation_train import K, ROOT, ROLES, bind, evaluate, read, unchanged, weighted_ci


def main():
    source_dir=ROOT/'source'
    proof=source_dir/'matched-labels-accepted.json'
    accepted=read(proof)
    features=source_dir/'supervision.npz'
    receipt=source_dir/'complete.json'
    picks=source_dir/'held-picks.json'
    if (accepted['receipt']!=bind(receipt) or read(receipt)['supervision']!=bind(features)
            or accepted['picks']!=bind(picks)):
        raise ValueError('The experience sample and held actions require accepted outcome signatures')
    with np.load(features,allow_pickle=False) as f:
        held=f['role']==1
        source={name:f[name][held] for name in ('recordings','natural','weight','tokens')}
        valid=np.arange(K)[None]<f['counts'][held,None]
        metrics={v:f[v+'_actual'][held] for v in ('v1','v2')}
    selection=read(picks)
    if selection['tokens']!=source['tokens'].tolist():
        raise ValueError('Held source observation token order changed')
    idx={role:np.asarray(selection['slot_rank'][role]) for role in ROLES}
    found={}
    for protocol,values in metrics.items():
        predicted={name:evaluate(values,pos,valid,source)[1] for name,pos in idx.items()}
        sources={'whole':np.ones(int(held.sum())),'natural':source['natural'],'source_population':source['weight']}
        names=('net','joint_safety_score_delta','progress_delta','selected')
        found[protocol]={label:{name:weighted_ci(predicted[ROLES[1]][name].astype(float)-predicted[ROLES[0]][name],
                                                  weights.astype(float),source['recordings']) for name in names}
                         for label,weights in sources.items()}
    output={'source_training':bind(proof),'observation_rows':len(source['tokens']),
            'cluster':'held original recordings','physical_slot_changed_between_heads':int((idx[ROLES[0]]!=idx[ROLES[1]]).sum()),
            'actual_minus_original_label_arms':found}
    unchanged(source_dir/'held-paired.json',output)
    print(output['physical_slot_changed_between_heads'],found['v2']['whole'])


if __name__=='__main__':
    main()
