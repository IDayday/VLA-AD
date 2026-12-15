"""Verify reference latency outputs against full scientific native TEST policy."""
from s215_common_v1 import *
import pickle

def main():
    setup('native_performance_identity','metric');import numpy as np,pandas as pd
    accepted=read(OUT/'performance/ACCEPTANCE.json');source=read(OUT/'generation/formal/COMPLETE.json')
    native=np.load(source['arrays']['path']);where={int(i):j for j,i in enumerate(native['indices'])}
    checks=[];changed={};primary=None
    for entry in accepted['rows']:
        d=read(entry['source']['path']);assert ref(d['arrays']['path'])==d['arrays'];z=np.load(d['arrays']['path'])
        positions=[where[int(i)] for i in z['indices']];expected=native['selected'][positions]
        assert np.array_equal(z['choices'],native['choice'][positions])
        error=float(abs(z['trajectories']-expected).max())
        checks.append(dict(card=entry['card'],scenes=len(set(z['indices'].tolist())),requests=len(z['indices']),
            maximum_trajectory_error=error,choice_exact=True,output_bit_identical_to_full_native_TEST=error==0.))
        if entry['card']==0:
            primary={int(i):t.copy() for i,t in zip(z['indices'],z['trajectories'])}
            changed={i:t for i,t in primary.items() if not np.array_equal(t,native['selected'][where[i]])}
    score_error=0.;maximum_score_error=0.;discrete_exact=True
    if changed:
        from s215_metric_v1 import initialize,score_case
        from nv2_common import sampling
        from nv2_fast_ec import aggregate
        from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
        data=read(NV/'resources/DATA.json');initialize('performance_changed_v1')
        for i,plan in changed.items():
            case=data['rows'][i];cache=read(NV/f'results/TEST/case{i:06d}/COMPLETE.json')['cache']
            score_case(dict(index=i,token=case['token'],plan=plan,cache=cache,scope='performance_changed_v1'))
        records=[]
        for i in native['indices']:
            token=data['rows'][int(i)]['token'];scope='performance_changed_v1' if int(i) in changed else 'formal'
            r=read(OUT/f'metric/{scope}/cases'/token/'COMPLETE.json')
            with open(r['raw']['path'],'rb') as f:records.append(pickle.load(f))
        frame=pd.DataFrame(records);actual=compute_final_scores(aggregate(infer_start_adjacent_mapping(frame),frame,sampling())).sort_values('token')
        expected=pd.read_csv(read(OUT/'summary/TEST/COMPLETE.json')['CSV']['path'],float_precision='round_trip').sort_values('token')
        delta=100*(actual['score'].to_numpy()-expected['score'].to_numpy());score_error=float(delta.mean());maximum_score_error=float(abs(delta).max())
        discrete_exact=all(np.array_equal(actual[k].to_numpy(),expected[k].to_numpy()) for k in ['no_at_fault_collisions','drivable_area_compliance'])
        assert discrete_exact and maximum_score_error<.001
        file=OUT/'performance/RECHECKED_FULL_POLICY.csv';actual.to_csv(file,index=False)
    save(OUT/'performance/OUTPUT_IDENTITY_V1.json',dict(status='PASS_S215_NATIVE_REFERENCE_PERFORMANCE_OUTPUT_AND_TRUE_SCORE',
        checks=checks,source_scientific_acceptance=ref(OUT/'ACCEPTANCE.json'),
        performance=ref(OUT/'performance/ACCEPTANCE.json'),distinct_changed_scenes=len(changed),
        maximum_true_scene_ePDMS_error=maximum_score_error,population_mean_ePDMS_error=score_error,
        NC_DAC_exact=discrete_exact,true_score_reused_only_if_bit_identical=not changed,
        no_native_model_or_selection_protocol_change=True))
    print('S215_NATIVE_LATENCY_TRUE_POLICY_IDENTITY_ACCEPTED',max(r['maximum_trajectory_error'] for r in checks),maximum_score_error,flush=True)

if __name__=='__main__':main()
