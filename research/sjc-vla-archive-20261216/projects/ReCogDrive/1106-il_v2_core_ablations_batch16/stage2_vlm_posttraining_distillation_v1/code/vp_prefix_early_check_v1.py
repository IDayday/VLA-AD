"""One bounded five-minute content audit of an actually running prefix shard."""
from vp_common_v2 import *
import argparse
def main(shard):
    task=f'b16_vlm_frozen_prefix_p{shard:02d}_v2';pool=Path('/mnt/workspace/compute-pool/pools/main')
    start=read(pool/'claims'/task/'STARTED.json');began=datetime.datetime.fromisoformat(start['time']).timestamp()
    meta=read(NV/'resources/DATA.json');total=len(meta['rows'][shard::4]);deadline=began+660
    while True:
        for rank in range(16):
            p=ROOT/'launches/prefix'/f'shard{shard:02d}'/f'rank{rank:02d}.log'
            if p.exists():
                with p.open('rb') as f:f.seek(max(0,p.stat().st_size-4096));tail=f.read().decode(errors='replace')
                if 'Traceback (most recent call last):' in tail:raise RuntimeError(dict(task=task,rank=rank,log=str(p),tail=tail))
        if time.time()-began>=300:
            proofs=[];workers=[]
            for rank in range(16):
                base=ROOT/'cache/language_inputs/workers'/f'shard{shard:02d}_rank{rank:02d}'
                paths=[Path(str(base)+'_COMPLETE.json'),Path(str(base)+'_LIVE.json')];live=next((read(p) for p in paths if p.exists()),None)
                workers.append(live)
                for i in list(range(len(meta['rows'])))[shard::4][rank::16][:2]:
                    p=ROOT/'cache/language_inputs/cases'/meta['rows'][i]['token']/'COMPLETE.json'
                    if not p.exists():continue
                    d=read(p);assert d['index']==i and d['shape']==[1,2800,1536] and d['language_output_error']==0.,d
                    assert ref(d['array']['path'])==d['array'];proofs.append(ref(p))
            if len(proofs)==32 and all(x is not None for x in workers):
                save(ROOT/'acceptance'/f'PREFIX_SHARD{shard:02d}_EARLY_V1.json',dict(status='PASS_ACTUAL16_PREFIX_FIRST_FIVE_MINUTE_CONTENT',task=task,
                     total=total,workers=workers,all_16_workers_first_two_cached_inputs_exact=True,records=proofs,source=ref(pool/'claims'/task/'STARTED.json'),time=stamp()))
                print('PREFIX_ACTUAL16_FIRST_CONTENT_PASS',task,'validated',len(proofs),'worker_progress',sum(x.get('completed',x.get('scenes',0)) for x in workers),flush=True);return
        if time.time()>deadline:raise RuntimeError('Prefix audit exceeded first-ten-minute coverage deadline: '+task)
        time.sleep(30)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);main(p.parse_args().shard)
