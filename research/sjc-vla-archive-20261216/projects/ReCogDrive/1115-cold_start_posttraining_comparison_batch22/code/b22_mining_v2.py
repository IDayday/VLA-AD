"""Only BAL: freshly generated original IL S0 + full TRAIN official EC."""
from b22_common_v1 import *
import argparse,concurrent.futures,multiprocessing,pickle,resource

def main(group):
    import numpy as np
    assert group.endswith('BAL') and group in GROUPS
    cfg=read(ROOT/'cold_start'/group/'formal/COMPLETE.json')
    meta=read(ROOT/'manifests/DATA_V2.json');neighbors=read(ROOT/'manifests/NEIGHBORS_V1.json')['neighbors']
    mapping=np.load(cfg['mapping']['path'],mmap_mode='r');arrays={}
    for rank,path in enumerate(cfg['rank_receipts']):
        receipt=read(path);assert 'Base_S0' in receipt['arrays']
        arrays[rank]=np.load(receipt['arrays']['Base_S0'],mmap_mode='r')
    folder=ROOT/'cold_start'/group/'hard_mining_v2';folder.mkdir(parents=True,exist_ok=True)
    from b22_v2_cpu_v1 import initialize,simulate_job,aggregate
    begin=time.monotonic();cpu=time.process_time();records={};calls=0
    initialize()  # Parent must know navsim enum classes before receiving pickled records.
    ids=meta['indices']['TRAIN'];parts=[ids[j:j+1024] for j in range(0,len(ids),1024)]
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        for part,indices in enumerate(parts):
            path=folder/f'chunk{part:03d}.pkl'
            if path.exists():
                with path.open('rb') as f:values=pickle.load(f)
            else:
                jobs=[]
                for i in indices:
                    rank,offset=map(int,mapping[i]);assert rank>=0
                    jobs.append(dict(row=meta['rows'][i],trajectories=[np.asarray(arrays[rank][offset])]))
                values=list(pool.map(simulate_job,jobs,chunksize=4))
                tmp=path.with_suffix('.tmp')
                with tmp.open('xb') as f:pickle.dump(values,f,protocol=5)
                os.link(tmp,path);tmp.unlink()
            assert [v['index'] for v in values]==indices
            for value in values:records[value['index']]=value['records'][0];calls+=1
            progress(calls,len(ids),'b22_BAL_Base_official_simulation_'+group)
    initialize();scores=aggregate(records,neighbors,ids);assert len(scores)==85813 and np.isfinite(scores).all()
    hard=[i for i,score in zip(ids,scores) if score<70];complement=sorted(set(ids)-set(hard))
    assert len(hard)+len(complement)==85813 and len(set(hard)&set(complement))==0
    # Count mismatch is not coerced; stops scientific use for identity review.
    assert len(hard)==3926,('Base_hard_definition_mismatch_needs_review',len(hard))
    metric=npz(folder/'S0_TRAIN_SCORES.npz',indices=np.asarray(ids,np.int64),ePDMS=scores)
    children=resource.getrusage(resource.RUSAGE_CHILDREN)
    save(folder/'COMPLETE.json',dict(status='PASS_B22_OWN_BAL_HARD_MINING',time=stamp(),group=group,
         cold_prefix=ref(ROOT/'cold_start'/group/'formal/COMPLETE.json'),neighbors=ref(ROOT/'manifests/NEIGHBORS_V1.json'),
         TRAIN=len(ids),hard=hard,nonhard=complement,hard_count=len(hard),nonhard_count=len(complement),
         threshold=70,Base_noise='S0',official_EC_all_TRAIN=True,scores=metric,
         wall_seconds=time.monotonic()-begin,actual_CPU_seconds=time.process_time()-cpu+children.ru_utime+children.ru_stime,
         GPU_hours=0,Base_inference_already_charged_own_cold_cache=True,NAT_not_involved=True))
    print('B22_OWN_BAL_MINING_COMPLETE',group,len(hard),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);a=p.parse_args();main(a.group)
