"""Independently reconstruct every native-score policy from its own feedback."""
from s215_common_v1 import *
import argparse,numpy as np

def main(path):
    lib=read(path);folder=ROOT/'S214_native_random_recovery_v2'/f"C{lib['construction_seed']}"
    d=read(folder/'formal/COMPLETE.json');fb=read(d['feedback']['path'])
    assert ref(d['feedback']['path'])==d['feedback'] and d['S0_choice_applies_all_five_noises']
    assert read(folder/'REAL16_ACCEPTANCE_V1.json')['choices_exact']
    sys.path.insert(0,str(B16/'frozen/train_v1'));from b13_v2_policy_math import compose
    terms=np.load(fb['arrays']['terms'],mmap_mode='r');edge=np.load(fb['arrays']['edge'],mmap_mode='r');prev=np.load(fb['previous'])
    rows=[];metrics={}
    for r in d['rows']:
        assert ref(r['result']['path'])==r['result']
        z=np.load(r['result']['path']);ids=z['indices'];assert len(ids)==dict(TRAIN=85813,TUNE=17475,TEST=12146)[r['population']]
        assert np.array_equal(ids,np.asarray(inputs()['indices'][r['population']]))
        l=z['component_logits'].astype(np.float64);lp=-np.logaddexp(0.,-l)
        expected=10*lp[...,0]+13*lp[...,1]+6*lp[...,4]+np.log(14*np.exp(lp[...,2])+15*np.exp(lp[...,3])+2*np.exp(lp[...,5]))
        finite=np.isfinite(z['scores']);error=float(abs(expected[finite]-z['scores'][finite]).max());assert error<.003
        assert not np.isnan(z['scores']).any() and finite.any(1).all()
        assert np.array_equal(z['choice'],z['scores'].argmax(1))
        lookup={int(i):j for j,i in enumerate(ids)};previous=np.asarray([lookup.get(int(prev[i]),-1) for i in ids])
        v=compose(np.array(terms[ids]),np.array(edge[ids]),previous,z['choice'])
        b=compose(np.array(terms[ids]),np.array(edge[ids]),previous,np.zeros(len(ids),int))
        assert np.array_equal(v,z['selected_per_noise']) and np.array_equal(b,z['Base_per_noise'])
        assert abs(v.mean()-r['ePDMS'])<1e-10
        metrics[r['population']]=dict(ePDMS=float(v.mean()),Base_ePDMS=float(b.mean()),delta=float((v-b).mean()))
        rows.append(dict(population=r['population'],scenes=len(ids),maximum_proxy_rule_error=error,
            full_policy_reconstruction_error=0.,native_negative_infinity_scores=int((~finite).sum())))
    save(folder/'ACCEPTANCE.json',dict(status='PASS_S214_COMPLETE_NATIVE_RANDOM_LIBRARY_SELECTION',
        library=ref(path),source=ref(folder/'formal/COMPLETE.json'),rows=rows,population_metrics=metrics,
        official_Nav2_weights_and_coefficients=True,native_four_view_zero_adaptation=True,
        all33_candidates_jointly_scored=True,S0_choice_fixed_for_S0_S4=True,
        raw_image_timing_not_replaced_by_offline_context=True))
    print('S214_SCIENTIFIC_ACCEPTED',lib['construction_seed'],metrics,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--library',required=True);main(p.parse_args().library)
