"""Independent comparison to previously accepted full-candidate raw feedback."""
from b21_native_setup_v1 import *
import pickle


def validate(root):
    native_setup('selected_policy_parity/'+str(os.getpid()),'v2')
    import numpy as np
    import b13_v2_metric as metric
    old_root=B13/'stage8_multi_experts/IL_v2/run_v1/full_feedback/v1/K32/formal/cases'
    maxima={key:0. for key in ['trajectory','states','weighted_metrics','weighted_weights','multiplicative','terms']}
    count=0;scenes=0
    for folder in sorted((Path(root)/'cases').iterdir()):
        proof=read(folder/'COMPLETE.json');old=read(old_root/folder.name/'COMPLETE.json')
        reference=np.load(old['arrays']['path']);assert old['doses'][0]==1.
        for source in proof['rows']:
            branch=read(source['path']);slot=branch['slot'];plans=np.load(branch['trajectories']['path'])['trajectories']
            error=float(abs(plans-reference['trajectories'][0,slot]).max());maxima['trajectory']=max(maxima['trajectory'],error)
            assert error<2e-4
            raw=pickle.loads(Path(branch['raw']['path']).read_bytes())
            for noise,record in enumerate(raw):
                fields=dict(states=record['ego_simulated_states'],weighted_metrics=record['weighted_metrics'],
                    weighted_weights=record['weighted_metrics_array'],multiplicative=record['multiplicative_metrics_prod'],
                    terms=np.asarray([metric.final(record,0.),metric.final(record,1.),metric.final(record,float('nan'))]))
                for key,value in fields.items():
                    error=float(abs(np.asarray(value)-reference[key][0,slot,noise]).max())
                    maxima[key]=max(maxima[key],error);assert error<1e-8,(folder.name,slot,noise,key,error)
            count+=1
        scenes+=1
    assert scenes and count
    return dict(scenes=scenes,unique_selected_branches=count,original_G5_trajectories=count*5,maximum_errors=maxima,
        independent_reference='accepted original K32 lambda1 full-candidate trajectories and float64 official raw policy arrays')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=validate(a.root)
    save(a.output,dict(status='PASS_B21_SELECTED_G_AND_RAW_SCORING_INDEPENDENT_PARITY',time=stamp(),**result))
    print('B21_SELECTED_POLICY_INDEPENDENT_PARITY',result,flush=True)
