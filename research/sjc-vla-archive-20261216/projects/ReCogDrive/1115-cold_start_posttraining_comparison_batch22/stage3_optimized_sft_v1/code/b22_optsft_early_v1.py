"""One scientific check 5-10 min into each actual formal segment, never interrupts."""
from b22_optsft_common_v1 import *
import math

def tail_record(path):
    with path.open('rb') as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-131072));lines=f.read().splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except (ValueError,UnicodeDecodeError):pass
    raise AssertionError(('no_complete_trace_record',str(path)))

def check(event):
    allowed=set(read(ROOT/'manifests/DATA_V2.json')['indices']['TRAIN'])
    for p in (ROOT/'resources/submissions').glob('*.json'):
        task=read(p);args=task['argv']
        if not any(str(v).endswith('b22_optsft_train_v1.py') for v in args):continue
        if '--scope' not in args or args[args.index('--scope')+1]!='formal':continue
        sp=Path('/mnt/workspace/compute-pool/pools/main/claims')/p.stem/'STARTED.json'
        if not sp.exists():continue
        dest=ROOT/'acceptance/early'/(p.stem+'.json')
        if dest.exists():continue
        start=read(sp);elapsed=time.time()-datetime.datetime.fromisoformat(start['time']).timestamp()
        if elapsed<300:continue
        group=args[args.index('--group')+1];folder=ROOT/'runs'/group/'FORMAL_V1/formal/attempts'/p.stem
        init=read(folder/'INITIALIZATION.json');cfg=read(ROOT/'configs'/group/'FORMAL_V1.json')
        assert init['world']==16 and init['manifest']['trainable_parameters']==33739011
        assert init['config']==cfg and init['manifest']['projection_frozen']
        assert len(start['allocation']['devices'])==16
        execution=read(ROOT/'configs'/group/'EXECUTION_V1.json')
        assert init['execution']==dict(microbatch=execution['microbatch'],backend=execution['backend'])
        rows=[]
        for rank in range(16):
            r=tail_record(folder/f'rank{rank:02d}_UPDATES.jsonl')
            assert r['update']>init['inherited'] and math.isfinite(r['gradient'])
            assert len(r['details'])==4 and all(math.isfinite(v['loss']) for v in r['details'])
            assert 0<=r['AMP_retries']<12 and r['lr']>0
            with (folder/f'rank{rank:02d}_EXPOSURE.jsonl').open() as f:
                for _ in range(2):
                    e=json.loads(next(f));assert len(e['indices'])==len(e['valid'])==4 and set(e['indices'])<=allowed
            rows.append(dict(rank=rank,last_update=r['update'],gradient=r['gradient'],lr=r['lr'],losses=[v['loss'] for v in r['details']]))
        save(dest,dict(status='PASS_OPTSFT_FORMAL_ACTUAL16_EARLY_CONTENT',time=stamp(),task=p.stem,group=group,
            elapsed_seconds=elapsed,late_if_over_ten_minutes=elapsed>600,actual_devices=16,rows=rows,
            initialization=ref(folder/'INITIALIZATION.json'),all_first_exposures_TRAIN=True,
            optimizer_updates_not_only_process_liveness=True))
        event('B22_OPTSFT_FORMAL_EARLY_SCIENCE_ACCEPTED',ref(dest))
