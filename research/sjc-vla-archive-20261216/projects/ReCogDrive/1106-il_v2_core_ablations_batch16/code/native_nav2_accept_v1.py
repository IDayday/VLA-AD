"""Independent checkpoint, scoring-rule and full-policy acceptance of official Nav2."""
from native_nav2_common_v1 import *
import numpy as np

def main():
 setup('independent_scientific_acceptance');from b13_v2_policy_math import compose
 complete=read(D/'formal/COMPLETE.json');protocol=read(D/'PROTOCOL.json');checkpoint=read(R/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json');assert protocol['view']=='four' and complete['no_training_or_calibration']
 assert sha(checkpoint['weights']['path'])=='6d909158ce4dbb3baf80775c9925b271868915ee9dcec6946c0dd9e57ebddc66'
 assert read(D/'REAL16_ACCEPTANCE.json')['DSW_choices_exact']
 cfg=read(read(R/'resources/NEW_BASELINE.json')['config']['path']);fb=read(cfg['feedback']);terms=np.load(fb['arrays']['terms'],mmap_mode='r');edges=np.load(fb['arrays']['edge'],mmap_mode='r');previous=np.load(fb['previous']);inputs=read(D/'INPUTS.json');rows=[];metrics={}
 for pop in ['TRAIN','TUNE','TEST']:
  row=next(x for x in complete['rows']if x['population']==pop);p=Path(row['result']['path']);assert sha(p)==row['result']['sha256'];z=np.load(p);ids=z['indices'];assert np.array_equal(ids,np.asarray(inputs['indices'][pop]));assert len(ids)==dict(TRAIN=85813,TUNE=17475,TEST=12146)[pop]
  v=z['component_logits'].astype(np.float64);logp=-np.logaddexp(0.,-v);expected=10*logp[...,0]+13*logp[...,1]+6*logp[...,4]+np.log(14*np.exp(logp[...,2])+15*np.exp(logp[...,3])+2*np.exp(logp[...,5]));error=float(abs(expected-z['scores']).max());assert error<.002 and np.isfinite(z['scores']).all();assert np.array_equal(z['choice'],z['scores'].argmax(1))
  lookup={int(i):j for j,i in enumerate(ids)};prev=np.asarray([lookup.get(int(previous[i]),-1)for i in ids]);value=compose(np.array(terms[ids]),np.array(edges[ids]),prev,z['choice']);base=compose(np.array(terms[ids]),np.array(edges[ids]),prev,np.zeros(len(ids),int));assert np.array_equal(value,z['selected_per_noise'])and np.array_equal(base,z['Base_per_noise']);assert abs(value.mean()-row['ePDMS'])<1e-10
  metrics[pop]=dict(ePDMS=float(value.mean()),Base_ePDMS=float(base.mean()),delta=float((value-base).mean()));rows.append(dict(population=pop,scenes=len(ids),maximum_proxy_rule_error=error,full_policy_reconstruction_error=0.,source=ref(p)))
 atomic(R/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json',dict(status='PASS_B16_OFFICIAL_NAV2_FULL_ORDINARY_REFERENCE',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),population_metrics=metrics,rows=rows,checkpoint=ref(R/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json'),source=ref(D/'formal/COMPLETE.json'),protocol=ref(D/'PROTOCOL.json'),official_v2_weights_and_coefficients=True,zero_training_or_front_adaptation=True,scoring_view='native four cameras',original_driver_view='front only',all_33_actual_candidates_jointly_scored=True,S0_scene_fixed_expert_for_S0_to_S4=True,not_native_DrivoR_64_proposal_system=True,legacy_Nav1_result_archived_not_formal_reference=True),True)
 print('OFFICIAL_NAV2_SCIENTIFIC_ACCEPTED',metrics,flush=True)
if __name__=='__main__':main()
