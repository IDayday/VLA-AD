"""Checkpointed CPU label shards and TRAIN-only priors; frozen v2 label kernel."""
from s218_labels_v2 import *
import math

def worker(a):
    setup('S218_label_blocks/'+str(a.shard),'metric');import numpy as np
    gate=read(EXTRA/'DSW_LABEL_ACCEPTANCE_V2.json');assert gate['source']==ref(ROOT/'code/s218_labels_v2.py')
    assert ref(B16/'resources/NEW_BASELINE.json')==read(EXTRA/'EXECUTION_SCOPE_V1.json')['baseline']
    ids=np.arange(115434)[a.shard::a.shards];out=EXTRA/'labels_v2'/f'part{a.shard:02d}';out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists():return
    blocks=[];done=0
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        for start in range(0,len(ids),256):
            ix=ids[start:start+256];folder=out/f'block{start//256:04d}';record=folder/'COMPLETE.json'
            if not record.exists():
                folder.mkdir(parents=True,exist_ok=True);labels=np.empty((len(ix),33,5,2),np.float32);valid=np.empty(labels.shape,bool);stats=[]
                futures={pool.submit(row_labels,int(i)):j for j,i in enumerate(ix)}
                for future in concurrent.futures.as_completed(futures):
                    j=futures[future];i,y,m,s=future.result();assert i==ix[j];labels[j]=y;valid[j]=m;stats.append(s)
                p=folder/'LABELS.npz';assert not p.exists(),'Preserve and audit an unaccepted partial block before retry'
                np.savez(p,indices=ix,labels=labels,valid=valid)
                save(record,dict(status='COMPLETE_S218_EXTRA_LABEL_CHECKPOINT_BLOCK',scenes=len(ix),arrays=ref(p),
                    stats=stats,label_kernel=gate['source'],no_G_regeneration=True))
            d=read(record);assert d['label_kernel']==gate['source'];blocks.append(ref(record));done+=len(ix)
            progress(done,len(ids),'S218_official_TLC_LK_labels_checkpointed')
    save(out/'COMPLETE.json',dict(status='COMPLETE_S218_CHECKPOINTED_LABEL_SHARD',scenes=len(ids),
        shard=a.shard,shards=a.shards,blocks=blocks,label_kernel=gate['source'],all_progress_independently_persisted=True))
    print('S218_LABEL_SHARD_SCIENTIFICALLY_READY',a.shard,len(ids),flush=True)

def merge(a):
    setup('S218_extra_labels_merge','metric');import numpy as np
    out=EXTRA/'labels_v2/merged';out.mkdir(parents=True,exist_ok=False)
    per_noise=np.lib.format.open_memmap(out/'per_noise.npy',mode='w+',dtype=np.float32,shape=(115434,33,5,2))
    valid=np.lib.format.open_memmap(out/'per_noise_valid.npy',mode='w+',dtype=bool,shape=per_noise.shape)
    seen=np.zeros(115434,bool)
    totals=dict(reconstructed=0,state_recomputed=0,official_no_red_condition=0,human_TLC_override_cases=0)
    refs=[]
    for shard in range(a.shards):
        receipt=EXTRA/f'labels_v2/part{shard:02d}/COMPLETE.json';d=read(receipt);refs.append(ref(receipt))
        for source in d['blocks']:
            assert ref(source['path'])==source;b=read(source['path']);assert ref(b['arrays']['path'])==b['arrays']
            with np.load(b['arrays']['path']) as z:
                ix=z['indices'];assert not seen[ix].any();per_noise[ix]=z['labels'];valid[ix]=z['valid'];seen[ix]=True
            for s in b['stats']:
                for key in ['reconstructed','state_recomputed','official_no_red_condition']:totals[key]+=s[key]
                totals['human_TLC_override_cases']+=int(s['human_TLC_override'])
    assert seen.all();per_noise.flush();valid.flush()
    mean=np.lib.format.open_memmap(out/'mean5.npy',mode='w+',dtype=np.float32,shape=(115434,33,2))
    mask=np.lib.format.open_memmap(out/'mean5_valid.npy',mode='w+',dtype=bool,shape=mean.shape)
    for start in range(0,115434,1024):
        m=np.asarray(valid[start:start+1024]).all(2);v=np.asarray(per_noise[start:start+1024]).mean(2)
        mean[start:start+1024]=np.where(m,v,np.nan);mask[start:start+1024]=m
    mean.flush();mask.flush();meta=read(NV/'resources/DATA.json');train=np.asarray(meta['indices']['TRAIN'])
    priors=[]
    for head in range(2):
        y=np.asarray(mean[train,:,head]);m=np.asarray(mask[train,:,head]);assert m.any()
        average=float(y[m].astype(float).mean());clipped=float(np.clip(average,1e-4,1-1e-4))
        priors.append(dict(head=['traffic_light_compliance','lane_keeping'][head],TRAIN_valid=int(m.sum()),
            raw_TRAIN_mean=average,bias_probability=clipped,bias_logit=float(np.log(clipped/(1-clipped))),
            TRAIN_candidates_with_failure=int((y[m]<1).sum()),TRAIN_zero=int((y[m]==0).sum())))
    populations=[]
    for pop in ['TRAIN','TUNE','TEST']:
        ix=np.asarray(meta['indices'][pop]);y=np.asarray(mean[ix]);m=np.asarray(mask[ix]);rows=[]
        for head in range(2):
            yy=y[:,:,head];mm=m[:,:,head];fully=mm.all(1)
            variation=np.ptp(yy[fully],axis=1)>0
            rows.append(dict(head=['TLC','LK'][head],valid=int(mm.sum()),total=int(mm.size),
                fully_labeled_scenes=int(fully.sum()),candidate_variation_scenes=int(variation.sum()),
                fraction_variation_among_fully_labeled=float(variation.mean()) if len(variation) else None))
        populations.append(dict(population=pop,scenes=len(ix),heads=rows))
    save(out/'COMPLETE.json',dict(status='READY_S218_FULL_OFFICIAL_EXTRA_LABELS_AND_TRAIN_PRIORS',
        scenes=115434,candidates=33,noises=5,heads=['TLC','LK'],mean5=str(out/'mean5.npy'),mean5_valid=str(out/'mean5_valid.npy'),
        per_noise=str(out/'per_noise.npy'),per_noise_valid=str(out/'per_noise_valid.npy'),
        priors=priors,population_coverage=populations,methods=totals,shards=refs,
        baseline=ref(B16/'resources/NEW_BASELINE.json'),label_kernel=ref(ROOT/'code/s218_labels_v2.py'),
        five_noise_mean_requires_all_five_labels_valid=True,unavailable_labels_remain_NaN_not_safety_values=True,
        prior_uses_TRAIN_only=True,no_G_trajectory_regeneration=True))
    print('S218_ALL_EXTRA_LABELS_AND_TRAIN_PRIORS_READY',json.dumps(priors),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge']);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=8);p.add_argument('--workers',type=int,default=8);a=p.parse_args();globals()[a.action](a)
