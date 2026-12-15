"""Shared initial pairing, separate warm-only branch, exact independent endpoint collection."""
from b21_common_v1 import *
import argparse,subprocess

def initial_pool(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==16
    logs=ROOT/f'resources/GT_pool_logs_v1/initial/shard{a.shard:03d}';logs.mkdir(parents=True,exist_ok=False);children=[];start=time.perf_counter()
    for rank,device in enumerate(devices):
        log=(logs/f'rank{rank:03d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(ROOT/'code/b21_pair_worker_v2.py'),'--scope','formal','--rank',str(rank),'--world','16',
             '--shard',str(a.shard),'--shards',str(a.shards),'--conditions',str(ROOT/'shared_prefix/raw_v2/COMPLETE.json')]
        child=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
    from b21_parent_progress_v1 import monitor
    total=len(read(B13/'stage4_v2/pairs/CASES.json')['cases'][a.shard::a.shards])
    monitor(children,ROOT/f'shared_prefix/GT_initial/shard{a.shard:03d}',total,'GT_initial')
    failed=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:failed.append(dict(rank=rank,exit_code=rc))
    assert not failed,failed
    save(logs/'COMPLETE.json',dict(status='COMPLETE_B21_GT_INITIAL_POOL',time=stamp(),shard=a.shard,shards=a.shards,seconds=time.perf_counter()-start))

def merge_initial(a):
    cases=read(B13/'stage4_v2/pairs/CASES.json')['cases'];rows=[];unqualified=[]
    original={r['token']:r for r in read(B13/'stage4_v2/pairs/FULL_ACCEPTANCE.json')['rows']}
    for j,case in enumerate(cases):
        path=ROOT/f'shared_prefix/GT_initial/shard{j%a.shards:03d}/cases'/case['token']/'COMPLETE.json';row=read(path)
        assert row['status']=='COMPLETE_B21_GT_PAIRED_CASE' and row['global_index']==case['global_index']
        assert row['high_quality_S0']==original[case['token']]['S0_high'],case['token']
        rows.append(dict(case=case,source=ref(path),high_quality=row['high_quality_S0']))
        if not row['high_quality_S0']:unqualified.append(dict(case=case,initial=ref(path)))
    assert len(rows)==3926 and sum(r['high_quality'] for r in rows)==2369 and len(unqualified)==1557
    save(ROOT/'manifests/GT_INITIAL_COMPLETE_V1.json',dict(status='PASS_B21_INITIAL_PAIRING_ALL_ATTEMPTS',time=stamp(),
        rows=rows,unqualified=unqualified,initial_qualified=2369,attempted=3926,
        own_raw_IL_prefix_used=True,only_S0_used_for_qualification=True,A64_not_read=True))
    collect('G2_INITIAL_ONLY',rows)

def warm_worker(a):
    from b21_native_setup_v1 import native_setup
    native_setup('GT_warm/'+a.scope+'/'+str(a.rank))
    import torch,numpy as np,concurrent.futures,multiprocessing
    from b21_pair_model_v1 import Model
    from b21_pair_worker_v2 import metric_init,optimize
    torch.set_num_threads(1)
    if a.scope=='DSW':
        x=read(B13/'stage4_v2/pair_strengthening/A64_WARM/CASES.json')['cases'][0]
        rows=[dict(case=x,initial=dict(path=str(B13/'stage4_v2/pairs/cases'/x['token']/'COMPLETE.json')))]
        model=Model();base=ROOT/'engineering/GT_warm_DSW_v1'
    else:
        rows=read(ROOT/'manifests/GT_INITIAL_COMPLETE_V1.json')['unqualified'];model=Model(ROOT/'shared_prefix/raw_v2/COMPLETE.json');base=ROOT/'G1_FULL_REFERENCE/GT_warm_v1'/f'shard{a.shard:03d}'
    rows=rows[a.shard::a.shards][a.rank::a.world];results=[]
    with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=metric_init) as pool:
        for row in rows:
            case=row['case'];result=optimize(model,case,pool,base/'cases'/case['token'],warm=Path(row['initial']['path']).parent);results.append(result)
            save(base/f'workers/rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=len(results),total=len(rows)),replace=True)
    save(base/f'workers/rank{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B21_GT_WARM_RANK',time=stamp(),scenes=len(rows)))
    if a.scope=='DSW':
        case=rows[0]['case'];old=B13/'stage4_v2/pair_strengthening/A64_WARM/cases'/case['token'];compare=[]
        for cap in [.005,.02,.1]:
            x=read(base/'cases'/case['token']/f'cap{cap:g}/COMPLETE.json');y=read(old/f'cap{cap:g}/COMPLETE.json');u=np.load(x['artifact']['path']);v=np.load(y['artifact']['path'])
            assert np.array_equal(u['parameters'],v['parameters']) and np.array_equal(u['trajectories'],v['trajectories']);assert x['selected']==y['selected']
            compare.append(dict(cap=cap,all_40_updates_and_S0_checkpoint_scores_bit_exact=True))
        save(ROOT/'engineering/WARM_S0_DSW_EQUIVALENCE_V1.json',dict(status='PASS_B21_MINIMAL_WARM_S0_EXACT_ARCHIVED_A64',time=stamp(),token=case['token'],rows=compare))
        print('B21_WARM_S0_PARITY_PASS',case['token'],flush=True)

def warm_pool(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==16
    logs=ROOT/f'resources/GT_pool_logs_v1/warm/shard{a.shard:03d}';logs.mkdir(parents=True,exist_ok=False);children=[];start=time.perf_counter()
    for rank,device in enumerate(devices):
        log=(logs/f'rank{rank:03d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'warm_worker','--scope','formal','--rank',str(rank),'--world','16','--shard',str(a.shard),'--shards',str(a.shards)]
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
    from b21_parent_progress_v1 import monitor
    total=len(read(ROOT/'manifests/GT_INITIAL_COMPLETE_V1.json')['unqualified'][a.shard::a.shards])
    monitor(children,ROOT/f'G1_FULL_REFERENCE/GT_warm_v1/shard{a.shard:03d}',total,'GT_A64_warm')
    errors=[]
    for p,log,rank in children:
        rc=p.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    save(logs/'COMPLETE.json',dict(status='COMPLETE_B21_GT_WARM_POOL',time=stamp(),seconds=time.perf_counter()-start,shard=a.shard,shards=a.shards))

def collect(group,rows):
    import numpy as np
    from b21_pair_worker_v2 import artifact
    selected=[r for r in rows if r['high_quality']];base=[];teacher=[];delta=[];cases=[];sources=[]
    for row in selected:
        d=read(row['source']['path']);cap=read(d['best']['path']);z=np.load(cap['selected_artifact']['path'])
        b=z['base_mean'].astype(np.float64);v=z['effective_delta'].astype(np.float64)
        base.append(b);teacher.append(b+v);delta.append(v);cases.append(row['case']);sources.append(row['source'])
    path=ROOT/group/'pairs/PAIRS.npz';arrays=dict(base=np.asarray(base),teacher=np.asarray(teacher),delta=np.asarray(delta),indices=np.asarray([c['global_index'] for c in cases],np.int64));pack=artifact(path,**arrays)
    if group=='G1_FULL_REFERENCE':
        gold=read(REPRO/'METHOD_SPEC.json')
        for key,spec in gold['paired_array_content'].items():
            assert hashlib.sha256(np.ascontiguousarray(arrays[key]).tobytes()).hexdigest()==spec['sha256'],key
    save(path.with_suffix('.json'),dict(status='READY_B21_OWN_QUALIFIED_PAIRS',time=stamp(),group=group,pairs=len(cases),rows=cases,sources=sources,artifact=pack,
        only_TRAIN=True,initial_only=group=='G2_INITIAL_ONLY',qualification='actual conditional S0>90 AND positive population marginal',
        G1_exact_archived_array_contents=group=='G1_FULL_REFERENCE'))

def merge_warm(a):
    initial=read(ROOT/'manifests/GT_INITIAL_COMPLETE_V1.json');rows=[r for r in initial['rows'] if r['high_quality']];warm=[]
    original={r['token']:r for r in read(B13/'stage4_v2/pair_strengthening/A64_WARM/ACCEPTANCE.json')['rows']}
    for j,row in enumerate(initial['unqualified']):
        case=row['case'];path=ROOT/f'G1_FULL_REFERENCE/GT_warm_v1/shard{j%a.shards:03d}/cases'/case['token']/'COMPLETE.json';d=read(path)
        assert d['high_quality_S0']==original[case['token']]['S0_high']
        item=dict(case=case,source=ref(path),high_quality=d['high_quality_S0']);warm.append(item)
        if item['high_quality']:rows.append(item)
    assert len(warm)==1557 and len(rows)==2386
    save(ROOT/'G1_FULL_REFERENCE/GT_warm_v1/COMPLETE.json',dict(status='PASS_B21_A64_ALL_UNQUALIFIED_ATTEMPTS',time=stamp(),attempted=1557,new_qualified=17,rows=warm))
    collect('G1_FULL_REFERENCE',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['initial_pool','merge_initial','warm_worker','warm_pool','merge_warm']);p.add_argument('--scope',default='DSW');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args();globals()[a.action](a)
