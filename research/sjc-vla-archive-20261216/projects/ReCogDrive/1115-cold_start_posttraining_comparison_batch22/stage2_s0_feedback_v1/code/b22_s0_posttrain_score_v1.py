"""All required policy rows, each noise's own neighbours, official vector aggregation."""
from b21_common_v1 import *
sys.path.insert(0,str(ROOT.parent/'code'))
from b21_pair_worker_v2 import artifact as npz
import argparse,concurrent.futures,multiprocessing,pickle,resource

def main(group,name,workers=13):
    import numpy as np,pandas as pd
    from b22_v2_cpu_v1 import initialize,simulate_job,ec,final
    prediction=read(ROOT/'evaluation'/group/name/'COMPLETE.json');data=np.load(prediction['artifact']['path'])
    ids=data['indices'].tolist();plans=data['trajectories'];meta=read(ROOT/'manifests/DATA_V2.json')
    graph=read(ROOT/'manifests/NEIGHBORS_V1.json')['neighbors'];seen=set(ids)
    assert all(graph[i]['previous'] is None or graph[i]['previous'] in seen for i in ids)
    folder=ROOT/'evaluation'/group/name/'official_v2';folder.mkdir(parents=True,exist_ok=True)
    records={};actual_CPU=0.;begin=time.monotonic();cpu=time.process_time()
    initialize()  # Resolve navsim classes in multiprocessing results in this parent.
    with concurrent.futures.ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        for part,start in enumerate(range(0,len(ids),512)):
            path=folder/f'chunk{part:03d}.pkl';subset=ids[start:start+512]
            if path.exists():
                with path.open('rb') as f:values=pickle.load(f)
            else:
                jobs=[dict(row=meta['rows'][i],trajectories=plans[start+j]) for j,i in enumerate(subset)]
                values=list(pool.map(simulate_job,jobs,chunksize=4));tmp=path.with_suffix('.tmp')
                with tmp.open('xb') as f:pickle.dump(values,f,protocol=5)
                os.link(tmp,path);tmp.unlink()
            assert [v['index'] for v in values]==subset
            for row in values:records[row['index']]=row['records'];actual_CPU+=row['CPU_seconds']
            progress(len(records),len(ids),'b22_official_EC_'+group+'_'+name)
    initialize()
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    scores=np.zeros((len(ids),5),np.float64);missing=[]
    for noise in range(5):
        table=[];miss=0
        for i in ids:
            r=dict(records[i][noise]);r.pop('ego_simulated_states',None);previous=graph[i]['previous']
            r['two_frame_extended_comfort']=ec(records[i][noise],records[previous][noise]) if previous is not None else float('nan')
            miss+=int(previous is None);table.append(r)
        frame=compute_final_scores(pd.DataFrame(table));value=frame['score'].to_numpy(np.float64)*100
        assert len(value)==len(ids) and np.isfinite(value).all();scores[:,noise]=value;missing.append(miss)
        for j in [0,len(ids)//2,len(ids)-1]:
            r=table[j];assert abs(final(records[ids[j]][noise],r['two_frame_extended_comfort'])-value[j])<1e-9
    artifact=npz(folder/'SCORES.npz',indices=np.asarray(ids,np.int64),scores=scores)
    children=resource.getrusage(resource.RUSAGE_CHILDREN)
    save(folder/'COMPLETE.json',dict(status='PASS_B22_FULL_OFFICIAL_V2_POLICY_SCORES',time=stamp(),group=group,name=name,
        prediction=ref(ROOT/'evaluation'/group/name/'COMPLETE.json'),weights=prediction.get('weights'),scenes=len(ids),
        population=read(prediction['spec']['path'])['population'],mean_ePDMS=float(scores.mean()),per_noise=scores.mean(0).tolist(),
        scene_means=float(scores.mean(1).mean()),scores=artifact,missing_incoming_counts=missing,
        all_policy_neighbors_from_same_checkpoint_and_noise=True,vector_aggregation_scalar_checks_passed=True,
        CPU_workers=workers,allocated_CPU_affinity=len(os.sched_getaffinity(0)),
        CPU_seconds_parent_and_children=time.process_time()-cpu+children.ru_utime+children.ru_stime,
        measured_simulation_CPU_seconds=actual_CPU,wall_seconds=time.monotonic()-begin,GPU_hours=0,
        no_historical_predictions_or_scores_loaded=True))
    print('B22_OFFICIAL_SCORE_COMPLETE',group,name,float(scores.mean()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--name',required=True);p.add_argument('--workers',type=int,default=13);a=p.parse_args();main(a.group,a.name,a.workers)
