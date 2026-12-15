"""CPU-only semantic acceptance of completed K1 feedback chunks/pools."""
from b13_common import *
import argparse

BASE=ROOT/'stage10_single_expert_control_v1'


def review(a):
    import numpy as np
    assert 0<=a.pool<8
    root=BASE/'feedback/full';start=a.pool*64;reference=np.load(
        W/'1028-drivor_trajectory_selection_batch8/analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r')
    meta=read(BASE/'CASES.json');teachers=np.array(meta['teacher_indices']);seen=[];rows=[];committed=0;teacher_count=0
    for rank in range(start,start+64):
        folder=root/f'workers/{rank:03d}'
        if a.mode=='initial':
            live=read(folder/'LIVE.json');assert 0<live['done']<=live['total']==len(range(rank,115434,512))
            committed+=live['done']
            if rank>=start+16:continue
            files=sorted((folder/'chunks').glob('*/COMPLETE.json'))[-1:]
        else:
            done=read(folder/'COMPLETE.json');assert done['world']==512 and done['rank']==rank and done['scenes']==len(range(rank,115434,512))
            committed+=done['scenes'];files=[folder/f'chunks/{c:04d}/COMPLETE.json' for c in range(done['chunks'])]
        assert files
        for path in files:
            proof=read(path)
            with np.load(proof['result']['path']) as z:
                ids=z['indices'];v=z['components'];assert v.shape==(len(ids),16,5,7) and np.all(ids%512==rank)
                assert all(np.isfinite(z[k]).all() for k in ['components','delta','trajectories','teacher_final'])
                assert not z['delta'][:,0].any() and np.max(abs(v[:,0]-reference[ids,0]))<1e-12
                flag=np.isin(ids,teachers);assert np.array_equal(z['is_teacher'],flag) and not z['teacher_final'][~flag].any()
                seen+=ids.tolist();teacher_count+=int(flag.sum())
            rows.append(dict(rank=rank,chunk=ref(path),scenes=proof['scenes']))
    assert len(seen)==len(set(seen))
    if a.mode=='complete':
        expected={i for rank in range(start,start+64) for i in range(rank,115434,512)}
        assert set(seen)==expected and committed==len(expected)
    destination=BASE/f'engineering/FULL_POOL{a.pool}_{"INITIAL_SEMANTICS" if a.mode=="initial" else "COMPLETION_REVIEW"}.json'
    atomic(destination,dict(status='PASS_B13_K1_FULL_POOL_INITIAL_PROGRESS' if a.mode=='initial' else 'PASS_B13_K1_FULL_POOL_COMPLETE_REVIEW',
        time=stamp(),pool=a.pool,committed_scenes=committed,sampled_scenes=len(seen),sampled_teacher_scenes=teacher_count,
        all64_ranks_progress_or_complete=True,mode=a.mode,checks=rows,Base_exact=True,finite_and_teacher_flags_checked=True,
        reviewer=ref(Path(__file__).resolve())),True)
    print('K1_POOL_SEMANTICS_PASS',a.pool,a.mode,'committed',committed,'checked',len(seen),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pool',required=True,type=int);p.add_argument('--mode',choices=['initial','complete'],default='initial');review(p.parse_args())
