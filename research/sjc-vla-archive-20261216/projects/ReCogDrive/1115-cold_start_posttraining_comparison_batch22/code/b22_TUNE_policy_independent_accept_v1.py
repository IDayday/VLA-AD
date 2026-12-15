"""CPU reaggregation of one first-completed full-TUNE policy per route, no new simulation."""
from b22_common_v1 import *
import pickle

def main():
    import numpy as np
    from b22_v2_cpu_v1 import initialize,ec,final
    meta=read(ROOT/'manifests/DATA_V2.json');graph=read(ROOT/'manifests/NEIGHBORS_V1.json')['neighbors']
    for group in GROUPS:
        out=ROOT/'acceptance'/group/'FULL_TUNE_CURRENT_POLICY_REAGGREGATION_V1.json'
        if out.exists():continue
        paths=list((ROOT/'evaluation'/group).glob('FORMAL_U*_TUNE/official_v2/COMPLETE.json'))
        if not paths:continue
        path=min(paths,key=lambda p:read(p)['time']);d=read(path)
        assert d['status']=='PASS_B22_FULL_OFFICIAL_V2_POLICY_SCORES' and d['population']=='TUNE' and d['scenes']==17475
        assert d['all_policy_neighbors_from_same_checkpoint_and_noise'] and sha(d['scores']['path'])==d['scores']['sha256']
        scored=np.load(d['scores']['path']);ids=scored['indices'].tolist();scores=scored['scores'];assert ids==meta['indices']['TUNE']
        assert scores.shape==(17475,5) and np.isfinite(scores).all() and scores.min()>=-1e-8 and scores.max()<=100+1e-8
        assert abs(float(scores.mean())-d['mean_ePDMS'])<1e-10 and np.allclose(scores.mean(0),d['per_noise'],rtol=0,atol=1e-10)
        prediction=read(d['prediction']['path']);assert prediction['weights']==d['weights'] and sha(d['prediction']['path'])==d['prediction']['sha256']
        plans=np.load(prediction['artifact']['path']);assert plans['trajectories'].shape==(17475,5,8,3)
        assert np.array_equal(plans['indices'],scored['indices']) and np.isfinite(plans['trajectories']).all()
        position={i:j for j,i in enumerate(ids)};samples=sorted({0,1,511,512,len(ids)//2,len(ids)//2+1,len(ids)-2,len(ids)-1})
        wanted={ids[j] for j in samples}
        wanted.update(graph[i]['previous'] for i in list(wanted) if graph[i]['previous'] is not None)
        assert all(i in position for i in wanted)
        chunks={position[i]//512 for i in wanted};records={};sources=[];initialize()
        for chunk in sorted(chunks):
            p=path.parent/f'chunk{chunk:03d}.pkl'
            with p.open('rb') as stream:values=pickle.load(stream)
            assert [v['index'] for v in values]==ids[chunk*512:(chunk+1)*512]
            for v in values:
                if v['index'] in wanted:records[v['index']]=v['records']
            sources.append(ref(p));del values
        error=0.;incoming=missing=0
        for j in samples:
            i=ids[j];previous=graph[i]['previous'];incoming+=previous is not None;missing+=previous is None
            for noise in range(5):
                relation=ec(records[i][noise],records[previous][noise]) if previous is not None else float('nan')
                error=max(error,abs(final(records[i][noise],relation)-scores[j,noise]))
        assert error<1e-9
        save(out,dict(status='PASS_B22_INDEPENDENT_FULL_TUNE_COVERAGE_AND_CURRENT_POLICY_EC_SAMPLES',time=stamp(),group=group,
            source=ref(path),weights=d['weights'],scenes=17475,noises=5,full_score_matrix_finite=True,
            whole_population_mean=d['mean_ePDMS'],sampled_scene_positions=samples,current_policy_incoming_pairs=incoming,missing_incoming_examples=missing,
            sampled_noise_comparisons=len(samples)*5,recomputed_max_error=error,source_chunks=sources,
            no_GPU_or_new_simulation=True,not_all_trajectories_independently_resimulated=True,not_a_frozen_final_representative=True,
            no_training_or_selection_decision_made=True))
        print('FULL_TUNE_OWN_POLICY_EC_AUDIT_PASS',group,d['mean_ePDMS'],error,flush=True)

if __name__=='__main__':main()
