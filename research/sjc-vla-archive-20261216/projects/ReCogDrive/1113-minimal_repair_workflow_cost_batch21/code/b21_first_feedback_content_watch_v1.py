"""One early scientific content check per own-library feedback branch."""
from b21_common_v1 import *


def main():
    import numpy as np
    folder=ROOT/'engineering/first_formal_feedback_v1';folder.mkdir(parents=True,exist_ok=True)
    aliases=read(ROOT/'resources/preprocessing_recovery_v4/COMPLETE.json')['aliases']
    groups=[('G1_FULL_REFERENCE','g1'),('G2_INITIAL_ONLY','g2')]
    while True:
        completed=[]
        for group,key in groups:
            out=folder/(group+'.json')
            if out.exists():completed.append(group);continue
            ident=aliases[f'b21_{key}_own_feedback_s00_v2'];started=POOL/'claims'/ident/'STARTED.json'
            if not started.exists():continue
            receipt=read(started);elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(receipt['time'])).total_seconds()
            if elapsed<300:continue
            root=ROOT/group/'feedback/v1/K32/formal/cases';samples=[]
            for case in root.iterdir():
                proof=case/'COMPLETE.json'
                if proof.exists():samples.append(proof)
                if len(samples)==4:break
            assert len(samples)==4,('Feedback running over five minutes without four completed scenes',ident)
            library=ROOT/group/'library/v1/COMPLETE.json';library_sha=sha(library)
            bank=np.load(read(library)['artifact']['path'])['delta'];rows=[]
            for path in samples:
                d=read(path);z=np.load(d['arrays']['path'])
                assert d['population']=='TRAIN' and d['K']==32 and d['doses']==[1.]
                assert d['library']['sha256']==library_sha
                assert z['trajectories'].shape==(1,33,5,8,3) and z['terms'].shape==(1,33,5,3)
                assert z['states'].dtype==np.float64 and np.isfinite(z['states']).all()
                assert np.array_equal(z['delta'][0],bank) and np.array_equal(bank[0],np.zeros(384,np.float32))
                assert np.isfinite(z['components']).all() and np.isfinite(z['conditional_own']).all()
                assert z['conditional_own'].min()>=-1e-8 and z['conditional_own'].max()<=100+1e-8
                if d['teacher32']:assert z['teacher_final'].shape==(1,33,8,3) and np.isfinite(z['teacher_final']).all()
                rows.append(dict(index=d['index'],source=ref(path),teacher32=d['teacher32'],all_arrays_and_library_identity_valid=True))
            save(out,dict(status='PASS_B21_FIRST_FORMAL_FEEDBACK_CONTENT',time=stamp(),group=group,task=ident,
                seconds_after_start=elapsed,node=receipt['owner']['node'],samples=rows,no_TEST_or_TUNE_records=True,
                actual_original_G_and_real_feedback_not_process_liveness_only=True))
            print('B21_FIRST_FORMAL_FEEDBACK_CONTENT_PASS',group,len(rows),elapsed,flush=True);completed.append(group)
        save(folder/'LIVE.json',dict(status='MONITORING_FIRST_FORMAL_CONTENT',time=stamp(),pid=os.getpid(),completed=completed),replace=True)
        if len(completed)==2:
            save(folder/'COMPLETE.json',dict(status='PASS_B21_BOTH_GROUPS_FIRST_FORMAL_FEEDBACK_CHECKED',time=stamp()));return
        time.sleep(60)


if __name__=='__main__':main()
