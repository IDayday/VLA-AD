"""Deferred DSW CPU check of both sides of new-candidate v2 comfort edges."""
from b13_common import *
import argparse


def main(a):
    K=1 if a.single_center else 10
    
    if a.single_center:from b13_il_k1_reserve import BASE as base
    else:base=ROOT/'supplement_20261106_e2e/IL_v2_full384'
    feedback=base/'feedback';merged=feedback/f'K{K}/merged/v1/L0/COMPLETE.json'
    if a.wait:
        print('IL_FULL384_CROSS_POLICY_REVIEW_WAITING',flush=True)
        while not merged.exists():time.sleep(60)
    environment('supplement_IL_full384/cross_policy_independent','v2')
    import numpy as np,pandas as pd
    from b13_v2_metric import ec
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    if a.single_center:from b13_il_k1_merge import ec_table
    else:from b13_il_full384_merge import ec_table
    manifest=read(feedback/'CASES.json');cases=manifest['cases'];where={c['token']:i for i,c in enumerate(cases)}
    receipt=read(merged);assert receipt['K']==K and receipt['dose']==1.5
    edges=np.load(receipt['arrays']['edge'],mmap_mode='r');terms=np.load(receipt['arrays']['terms'],mmap_mode='r')
    examples=[];policy_checks=[]
    for pop in ['TRAIN','TUNE','TEST']:
        pairs=[(i,where[c['previous']]) for i,c in enumerate(cases) if c['population']==pop and c['previous'] in where][:12]
        assert len(pairs)==12
        for i,p in pairs:
            c=read(feedback/f'K{K}/formal/cases'/cases[i]['token']/'COMPLETE.json')
            old=read(feedback/f'K{K}/formal/cases'/cases[p]['token']/'COMPLETE.json')
            with np.load(c['arrays']['path']) as z,np.load(old['arrays']['path']) as past:
                gap=c['start_time']-old['start_time'];matrix=ec_table(z['states'],past['states'],gap)[0]
                assert np.array_equal(matrix,edges[i])
                errors=[]
                for n in range(5):
                    for k,j in ([(1,1)] if K==1 else [(1,10),(10,1),(5,7),(8,4)]):
                        current=dict(start_time=c['start_time'],ego_simulated_states=z['states'][0,k,n])
                        previous=dict(start_time=old['start_time'],ego_simulated_states=past['states'][0,j,n])
                        official_ec=ec(current,previous);assert matrix[n,k,j]==official_ec
                        row=dict(**current,weighted_metrics=z['weighted_metrics'][0,k,n].copy(),
                            weighted_metrics_array=z['weighted_weights'][0,k,n].copy(),
                            multiplicative_metrics_prod=float(z['multiplicative'][0,k,n]),two_frame_extended_comfort=official_ec)
                        value=float(compute_final_scores(pd.DataFrame([row]))['score'].iloc[0])*100
                        t=terms[i,k,n];cached=float(t[0]+matrix[n,k,j]*(t[1]-t[0]))
                        error=abs(value-cached);assert error<1e-8;errors.append(error)
                examples.append(dict(population=pop,index=i,previous_index=p,actual_adjacent_pair=True,
                    both_current_and_previous_nonBase=True,checks=len(errors),maximum_score_error=max(errors),
                    maximum_edge_error=0))
        print('IL_FULL384_CROSS_POLICY_REVIEW_POPULATION_PASS',pop,flush=True)
    atomic(base/'CROSS_POLICY_INDEPENDENT_GATE.json',dict(status='PASS_SUPPLEMENT_IL_SINGLE_CENTER_BOTH_NONBASE_POLICY_EDGES' if K==1 else 'PASS_SUPPLEMENT_IL_FULL384_BOTH_NONBASE_OFFICIAL_POLICY_EDGES',time=stamp(),
        merged=ref(merged),examples=examples,checks=sum(r['checks'] for r in examples),
        official_scalar_ec_and_final_score_vs_vectorized_full_cross_candidate_edges=True,
        no_new_inference_or_training=True,not_a_performance_result=True),True)
    print('IL_FULL384_CROSS_POLICY_INDEPENDENT_GATE_PASS',len(examples),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--single-center',action='store_true');main(p.parse_args())
