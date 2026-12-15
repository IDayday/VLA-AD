"""Summarize the matched policy-gradient intervention and its preregistered interaction."""
import json
from pathlib import Path
import numpy as np

from paired_scores import clustered, per_scene
from score_pack import digest
from train_direct import dump


def read(p):return json.loads(p.read_text())


def main():
    root=Path('results/aux-preference-tune');training=Path('runtime/aux_preference_confirm/matched-exposure.json')
    proof=read(training)
    if not proof['detached_policy_equal'] or len(proof['seeds'])!=3 or proof['mode_count']!=9:
        raise ValueError('Unverified gradient controls')
    corpus=Path('runtime/corpus-raw/TUNE');by_token=dict(zip(np.load(corpus/'token.npy'),np.load(corpus/'session.npy'),strict=True));keys=sorted(by_token)
    sessions=np.asarray([by_token[t] for t in keys]);recipe=read(Path('config/aux-preference-confirm.json'))
    out={'scope':'complete TUNE, shared observations and original teacher, nine learning objectives',
         'training_audit_sha256':digest(training),'protocols':{}}
    for v in ('v1','v2'):
        native=read(root/v/'complete.json');mat={}
        if (native['scenes'],native['split'],len(native['models']))!=(17475,'TUNE',27):raise ValueError('Missing native score population')
        for t in recipe['trials']:
            source=root/v/t['name']/'per-scene.csv.gz';r=per_scene(source)
            if set(r)!=set(keys) or digest(source)!=native['models'][t['name']]['files_sha256'][source.name]:raise ValueError('Policy scoring identities changed')
            mat.setdefault(t['mode'],{})[t['seed']]=100*np.array([r[k] for k in keys])
        val={n:np.stack([g[s] for s in sorted(g)]) for n,g in mat.items()}
        if not np.array_equal(val['high_only'],val['residual_detached']):raise ValueError('Independently detached policy differs in native evaluation')
        def contrast(values):
            return dict(**clustered(values.mean(0),sessions),seed_differences=values.mean(1).tolist())
        paired={k:contrast(val['residual_stop']-val[k]) for k in val if k!='residual_stop'}
        interaction=(val['residual_stop']-val['shuffled_stop'])-(val['residual_joint']-val['shuffled_joint'])
        out['protocols'][v]={'scores':{n:{'mean':float(x.mean()),'seeds':x.mean(1).tolist()} for n,x in val.items()},
                             'residual_stop_minus':paired,'real_minus_shuffled_stop':contrast(val['residual_stop']-val['shuffled_stop']),
                             'real_minus_shuffled_joint':contrast(val['residual_joint']-val['shuffled_joint']),
                             'stop_minus_joint_difference_in_differences':contrast(interaction),'official_sha256':digest(root/v/'complete.json')}
    dump(root/'paired.json',out)
    print({v:p['stop_minus_joint_difference_in_differences']['mean_points'] for v,p in out['protocols'].items()},flush=True)


if __name__=='__main__':main()
