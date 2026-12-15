"""Compare the two successive history repairs in the same paired source-recording resamples."""
import argparse
import sys
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from history_sync_screen import summarize
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn

def run(scope):
    report=ROOT/'results/three-references-v1'/scope/'summary.json';signed=read(report)
    src=ROOT/'evidence/native/three-references-v1'/scope/'v2.2'
    pop={'TEST':'navtest','TUNE-confirmation':'tune-confirmation'}[scope];ds,tok,cases,g,session,_=pn.cohort(pop,'v2.2')
    fields=pn.score.V2_FIELDS;ns=['base','reconstructed-common','exact-base','actual-recurrent']
    values={r['name']:pn.decode(r,tok,cases,g,fields)[:,fields.index('score')] for r in pn.native_rows(src,ns,ds,'v2.2',tok)}
    a=values['exact-base']-values['reconstructed-common'];b=values['actual-recurrent']-values['exact-base']
    out=summarize(b-a,np.array([session[t] for t in tok]))
    if abs(a.mean()-signed['results']['v2.2']['pairwise']['exact-base__reconstructed-common']['score']['difference'])>1e-12:raise ValueError('Changed committed native values')
    keys,groups=np.unique([session[t] for t in tok],return_inverse=True)
    numerator=values['reconstructed-common']-values['base'];denominator=values['actual-recurrent']-values['base']
    an=np.bincount(groups,weights=numerator);bn=np.bincount(groups,weights=denominator)
    ix=np.random.default_rng(20261202).integers(len(keys),size=(6000,len(keys)))
    den=bn[ix].sum(axis=1);good=den>0
    ratio={'point':float(numerator.sum()/denominator.sum()),'recording_ci95':np.quantile(an[ix][good].sum(1)/den[good],[.025,.975]).tolist(),
           'positive_denominator_draws':int(good.sum()),'draws':len(ix)}
    path=report.parent/'paired-two-increments.json'
    atomic_json(path,{'status':'PASS','scope':scope,'second_minus_first':out,'matched_recovery_fraction':ratio,'first':float(a.mean()),'second':float(b.mean()),'source':sha(report)})
    print(scope,100*out['mean'],100*np.array(out['recording_ci95']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scope');run(p.parse_args().scope)
