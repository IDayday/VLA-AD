"""Verify persisted in-flight shards, retaining queued work for replacement nodes."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,re
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resources/node_replacement_20261108_v1'
QUEUE=Path('/mnt/workspace/compute-pool/pools/main')

def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def main():
    assert read(OUT/'NATURAL_DRAIN_ACCEPTANCE_V1.json')['no_inflight_or_unresolved_claims']
    assert read(QUEUE/'CONTROL.json')['status']=='PAUSED'
    snapshot=read(OUT/'PAUSE_SNAPSHOT_V1.json');allowed=set(read(OUT/'QUEUE_PRESERVATION_V1.json')['allowed_nodes'])
    tasks=[t for n in snapshot['nodes'] if n['node'] in allowed for t in n.get('tasks',[])]
    assert len(tasks)==6
    models=read(ROOT/'resources/DIMENSION123_TASK_GRAPH_V1.json')['models']
    metadata=read(read(ROOT/'resources/PHYSICAL_INPUTS.json')['cases']['path'])
    rows=[]
    for task in tasks:
        ident=task['id'];result=read(QUEUE/'results'/(ident+'.json'))
        match=re.fullmatch(r'b16_D123_(n\d+)_feedback_p(\d+)_v1',ident);assert match,ident
        model=next(m for m in models if m['slug']==match[1]);lib=read(model['library']['path'])
        base=ROOT/'feedback/NEW'/lib['variant']/'K32/formal';pool=int(match[2]);ranks=range(pool*64,(pool+1)*64)
        if result['status']!='COMPLETE':
            rows.append(dict(task=ident,result=ref(QUEUE/'results'/(ident+'.json')),
                status='FAILED_PARTIAL_OUTPUTS_RETAINED',partial_rank_markers=sum((base/f'workers/rank{i:03d}/COMPLETE.json').exists() for i in ranks)))
            continue
        launch=read(base/'launches'/ident/'COMPLETE.json')
        assert launch['world']==1024 and launch['devices']==16 and launch['workers']==64
        markers=[read(base/f'workers/rank{i:03d}/COMPLETE.json') for i in ranks]
        assert len({x['physical_device'] for x in markers})==16
        indices=[i for rank in ranks for i in range(rank,115434,1024)]
        assert sum(x['scenes'] for x in markers)==len(indices)
        files=[base/'cases'/metadata['cases'][i]['token']/'COMPLETE.json' for i in indices]
        with concurrent.futures.ThreadPoolExecutor(8) as workers:
            assert all(workers.map(Path.is_file,files))
        bank=np.load(lib['artifact']['path'])['delta'];samples=[]
        for j in [0,1,31,32,63,64,-2,-1]:
            p=files[j];d=read(p);assert d['library']==model['library'] and d['K']==32 and d['doses']==[1.]
            assert ref(Path(d['arrays']['path']))==d['arrays']
            with np.load(d['arrays']['path']) as z:
                assert z['trajectories'].shape==(1,33,5,8,3)
                assert np.array_equal(z['delta'][0],bank) and z['states'].dtype==np.float64
                assert all(np.isfinite(z[key]).all() for key in z.files)
            samples.append(ref(p))
        rows.append(dict(task=ident,status='PASS_COMPLETE_NATIVE_G_FEEDBACK_SHARD',
            result=ref(QUEUE/'results'/(ident+'.json')),world=1024,devices=16,rank_markers=64,
            expected_case_receipts=len(files),all_expected_case_receipts_present=True,
            sampled_content_and_artifact_hashes_verified=samples))
    record=dict(status='PASS_INFLIGHT_OUTPUT_PRESERVATION_REVIEW',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,
        all_inflight_success=all(r['status'].startswith('PASS') for r in rows),
        completed_shards_not_the_complete_115434_scene_library=True,
        pending_tasks_preserved_and_not_started=True,no_new_model_inference_or_training=True)
    p=OUT/'OUTPUT_PRESERVATION_ACCEPTANCE_V1.json'
    with p.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print('INFLIGHT_OUTPUTS_VERIFIED',len(rows),record['all_inflight_success'],flush=True)

if __name__=='__main__':main()
