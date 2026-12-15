"""Stage2 scientific checks from committed local outputs, no extra cloud queries."""
from b19_common import *
import math

def main():
    import numpy as np
    while True:
        checks=[]
        for branch in BRANCHES:
            root=branch_root(branch)
            manifest=root/'pairs/CASES.json'
            if not manifest.exists():continue
            cases=read(manifest)['cases']
            # Public start receipts avoid directory mtimes changing at completion.
            cache_dest=root/'acceptance/EARLY_POST384_FORMAL_V1.json'
            starts=[]
            for pool in range(4):
                claim=Path('/mnt/workspace/compute-pool/pools/main/claims')/('b19_s2_'+branch.lower()+f'_post_formal_p{pool:02d}_v1')/'STARTED.json'
                if claim.exists():starts.append(datetime.datetime.fromisoformat(read(claim)['time']).timestamp())
            if starts and not cache_dest.exists() and time.time()-min(starts)>=300:
                source=ref(root/'base/SOURCE_SELECTION_V1.json');rows=[]
                actual16=read(root/'acceptance/LANGUAGE_POST384_REAL16_V1.json')
                assert actual16['status']=='PASS_B19_S2_LANGUAGE_POST384_ACTUAL16'
                for rank in range(128):
                    folder=root/'input_cache_post/v1/formal'/f'rank{rank:03d}';checkpoint=folder/'CHECKPOINT.json'
                    if not checkpoint.exists():continue
                    cp=read(checkpoint);assert cp['source']==source
                    done=int(cp['completed']);expected=np.arange(rank,115434,128)
                    assert cp['total']==len(expected) and 0<=done<=len(expected)
                    assert np.array_equal(np.load(folder/'indices.npy'),expected)
                    if done<8:continue
                    z=np.load(folder/'z.npy',mmap_mode='r');mask=np.load(folder/'mask.npy',mmap_mode='r');aux=np.load(folder/'aux.npy',mmap_mode='r')
                    assert z.shape==(len(expected),2800,384) and z.dtype==np.float32
                    assert mask.shape==(len(expected),2800) and mask.dtype==np.bool_
                    assert aux.shape==(len(expected),24) and aux.dtype==np.float32
                    take=[0,done-1];assert np.isfinite(z[take]).all() and np.isfinite(aux[take]).all()
                    assert np.all(mask[take].sum(1)>0) and np.all(np.square(z[take]).mean((1,2))>0)
                    completed=folder/'COMPLETE.json'
                    if completed.exists():
                        c=read(completed);assert c['source']==source and c['language_recomputed'] and not c['old_final_language_outputs_reused']
                        assert c['device_name']=='PPU-ZW810E' and c['world']==128
                    rows.append(dict(rank=rank,completed=done,total=len(expected),sample_indices=expected[take].tolist(),checkpoint_snapshot=cp,live_checkpoint_path=str(checkpoint),complete=ref(completed) if completed.exists() else None))
                    if len(rows)==32:break
                if len(rows)>=16:
                    save(cache_dest,dict(status='PASS_B19_S2_EARLY_FORMAL_POST384_CONTENT',branch=branch,rows=rows,time=stamp(),source=source,
                        actual16_source=ref(root/'acceptance/LANGUAGE_POST384_REAL16_V1.json'),finite_written_prefix_samples=True,
                        complete_population_acceptance_still_required=True,earliest_task_start=datetime.datetime.fromtimestamp(min(starts),datetime.timezone.utc).isoformat()))
                    print('B19_S2_SCIENTIFIC_PASS',branch,'formal_post384_cache',len(rows),flush=True)
            for phase in ['initial','A64']:
                launches=root/'pairs/launches'/phase/'formal';dest=root/'acceptance'/f'EARLY_GT_{phase}_V1.json'
                started=list(launches.glob('pool*')) if launches.exists() else []
                if started and not dest.exists() and time.time()-min(p.stat().st_mtime for p in started)>=300:
                    picked=cases if phase=='initial' else read(root/'pairs/A64/CASES.json')['cases'];rows=[]
                    for c in picked[:96]:
                        path=root/('pairs/cases' if phase=='initial' else 'pairs/A64/cases')/c['token']/'COMPLETE.json'
                        if not path.exists():continue
                        d=read(path);assert ref(d['model']['path'])==d['model'];assert read(d['model']['path'])==read(root/'base/COMPLETE.json')
                        for cap in d['caps']:
                            packet=read(cap['path']);assert packet['steps']==(24 if phase=='initial' else 40)
                            assert packet['base_native_error']<2e-4 and all(math.isfinite(x) for x in packet['gradients'])
                            assert packet['source_features']['model']==ref(root/'base/COMPLETE.json')
                        rows.append(ref(path))
                        if len(rows)>=4:break
                    if rows:
                        save(dest,dict(status='PASS_B19_S2_EARLY_REAL_GT_CONTENT',phase=phase,branch=branch,rows=rows,time=stamp()))
                        print('B19_S2_SCIENTIFIC_PASS',branch,'GT_'+phase,len(rows),flush=True)
            feed=root/'resources/FEEDBACK_CASES.json';launches=root/'feedback/K32/formal/launches';dest=root/'acceptance/EARLY_FORMAL_FEEDBACK_V1.json'
            started=list(launches.glob('*')) if launches.exists() else []
            if feed.exists() and started and not dest.exists() and time.time()-min(p.stat().st_mtime for p in started)>=300:
                m=read(feed);rows=[]
                for i in m['teacher32'][:64]:
                    c=m['cases'][i];path=root/'feedback/K32/formal/cases'/c['token']/'COMPLETE.json'
                    if not path.exists():continue
                    d=read(path);assert d['library']==ref(root/'library/COMPLETE.json') and d['teacher32']
                    with np.load(d['arrays']['path']) as z:
                        assert z['trajectories'].shape==(1,33,5,8,3) and all(np.isfinite(z[k]).all() for k in z.files)
                        assert np.max(abs(z['conditional_own'][0,0]-c['base_own']))<1e-8
                        assert z['components'].min()>=-1e-8 and z['components'].max()<=1+1e-8
                    rows.append(ref(path))
                    if len(rows)>=4:break
                if rows:
                    save(dest,dict(status='PASS_B19_EARLY_FORMAL_FEEDBACK_CONTENT',branch=branch,rows=rows,time=stamp()))
                    print('B19_S2_SCIENTIFIC_PASS',branch,'feedback',len(rows),flush=True)
            cfg=read(ROOT/f'configs/{branch}_K32_L1_S20261027.json');run=root/'workflow/runs'/cfg['name']/'formal';dest=root/'acceptance/EARLY_A3_FORMAL_V1.json';live=run/'epoch1/LIVE.json'
            if live.exists() and not dest.exists() and (time.time()-run.stat().st_mtime>=300 or (run/'COMPLETE.json').exists()):
                d=read(live);assert d['calls']==3 and math.isfinite(d['loss']) and math.isfinite(d['gradient']) and d['step']>0
                save(dest,dict(status='PASS_B19_EARLY_FORMAL_A3_LEARNING',branch=branch,first_epoch=d,time=stamp()))
                print('B19_S2_SCIENTIFIC_PASS',branch,'A3',d['step'],d['loss'],flush=True)
            checks.append(branch)
        save(ROOT/'resources/science_observer/LIVE.json',dict(status='ACTIVE_B19_S2_LOCAL_SCIENTIFIC_OBSERVER',pid=os.getpid(),branches=checks,time=stamp()),replace=True)
        if all((branch_root(b)/'acceptance/FULL_RESULTS_V1.json').exists() for b in BRANCHES):return
        time.sleep(60)

if __name__=='__main__':main()
