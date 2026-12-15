"""TRAIN-only labels and simultaneous native A targets; no Oracle/TEST/TUNE candidate table."""
from b21_common_v1 import *
import argparse,concurrent.futures,resource

def main(a):
    import numpy as np
    start=time.perf_counter();cpu=time.process_time();library=read(a.library);library_sha=sha(a.library)
    assert library['K']==32 and library['dose']==1.
    physical=read(ROOT/'resources/PHYSICAL_INPUTS_V1.json');manifest=read(physical['cases']['path']);meta=read(NV/'resources/DATA.json')
    ids=np.asarray(meta['indices']['TRAIN'],np.int64);teacher_ids=np.asarray(manifest['teacher32'],np.int64)
    assert len(ids)==85813 and len(teacher_ids)==32768 and set(teacher_ids.tolist())<=set(ids.tolist())
    group=library['group'];base=ROOT/group/'feedback/v1/K32/formal/cases';out=ROOT/group/'feedback/merged_v1';out.mkdir(parents=True,exist_ok=False)
    arrays={};shapes=dict(components=(len(ids),33,5,6),conditional_marginal=(len(ids),33,5),conditional_own=(len(ids),33,5))
    for key,shape in shapes.items():arrays[key]=np.lib.format.open_memmap(out/(key+'.npy'),mode='w+',dtype=np.float64,shape=shape)
    target=np.empty((len(teacher_ids),33,8,3),np.float32);where={int(i):j for j,i in enumerate(teacher_ids)};teacher_done=np.zeros(len(teacher_ids),bool)
    unit=np.load(library['artifact']['path'])['delta'];assert unit.shape==(33,384)
    def load(position):
        index=int(ids[position]);case=manifest['cases'][index];proof=read(base/case['token']/'COMPLETE.json')
        assert proof['index']==index and proof['population']=='TRAIN' and proof['K']==32 and proof['doses']==[1.]
        assert proof['library']['sha256']==library_sha
        pack=np.load(proof['arrays']['path']);assert np.array_equal(pack['delta'][0],unit)
        values={key:pack[key][0].copy() for key in shapes}
        if index in where:assert proof['teacher32'];values['teacher_final']=pack['teacher_final'][0].copy()
        return position,values
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        pending={pool.submit(load,i) for i in range(32)};next_position=32;count=0
        while pending:
            complete,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in complete:
                position,values=future.result()
                for key in shapes:arrays[key][position]=values[key]
                index=int(ids[position])
                if index in where:target[where[index]]=values['teacher_final'];teacher_done[where[index]]=True
                count+=1
                if next_position<len(ids):pending.add(pool.submit(load,next_position));next_position+=1
            if count%1024<32:
                progress(count,len(ids),'B21_merge_TRAIN_labels_and_teacher')
    for array in arrays.values():array.flush();assert np.isfinite(array).all()
    assert teacher_done.all() and np.isfinite(target).all()
    np.save(out/'INDICES.npy',ids)
    from b21_pair_worker_v2 import artifact
    teacher=artifact(out/'TEACHER32.npz',indices=teacher_ids,final_states=target)
    # The fixed library is scene-independent. This dense compatibility table
    # contains no observations or labels for TUNE/TEST; its cost is recorded.
    delta=np.lib.format.open_memmap(out/'delta.npy',mode='w+',dtype=np.float32,shape=(len(meta['rows']),33,384))
    for begin in range(0,len(delta),512):delta[begin:begin+512]=unit[None]
    delta.flush()
    save(out/'COMPLETE.json',dict(status='PASS_B21_OWN_TRAIN_ONLY_FEEDBACK_AND_EXACT_G_TEACHER',time=stamp(),group=group,
        source_library=ref(a.library),indices=str(out/'INDICES.npy'),scenes=len(ids),candidates=33,noises=5,
        arrays={key:str(out/(key+'.npy')) for key in shapes},teacher_final=teacher,delta_path=str(out/'delta.npy'),
        row_lookup='Feedback arrays are TRAIN-local, indexed by INDICES.npy; never directly by global scene index',
        only_TRAIN=True,no_TUNE_or_TEST_candidate_feedback_created=True,no_Oracle_search=True,
        actual_teacher_created_with_candidate_feedback=True,teacher_count=32768,
        cost=dict(wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,GPU_count=0,
            independent_scene_labels=len(ids),candidate_noise_feedback=len(ids)*33*5)))
    print('B21_TRAIN_LABELS_AND_TEACHER_READY',group,len(ids),len(teacher_ids),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--library',required=True);main(p.parse_args())
