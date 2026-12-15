"""Audit completed shard counts/end cases; global audit checks every case later."""
from vp_common_v2 import *
import argparse
def main(shard):
    dest=ROOT/'acceptance'/f'PREFIX_SHARD{shard:02d}_FINISHED_V1.json'
    if dest.exists():assert read(dest)['status']=='PASS_PREFIX_SHARD_PROCESS_AND_END_CASES';return
    meta=read(NV/'resources/DATA.json');packet=read(ROOT/'cache/language_inputs'/f'SHARD{shard:02d}_COMPLETE.json');proofs=[]
    for rank in range(16):
        p=ROOT/'cache/language_inputs/workers'/f'shard{shard:02d}_rank{rank:02d}_COMPLETE.json';d=read(p)
        indices=list(range(len(meta['rows'])))[shard::4][rank::16]
        assert d['scenes']==len(indices) and d['status']=='COMPLETE_LANGUAGE_INPUT_SHARD_RANK'
        row=meta['rows'][indices[-1]];q=ROOT/'cache/language_inputs/cases'/row['token']/'COMPLETE.json';last=read(q)
        assert last['index']==row['global_index'] and ref(last['array']['path'])==last['array']
        proofs.append(dict(rank=rank,scenes=d['scenes'],worker=ref(p),final_case=ref(q)))
    assert sum(x['scenes'] for x in proofs)==packet['scenes']==len(meta['rows'][shard::4])
    save(dest,dict(status='PASS_PREFIX_SHARD_PROCESS_AND_END_CASES',shard=shard,scenes=packet['scenes'],workers=proofs,
        first5minute=ref(ROOT/'acceptance'/f'PREFIX_SHARD{shard:02d}_EARLY_V1.json'),full_per_case_metadata_audit_still_waits_all_four_shards=True,time=stamp()))
    print('PREFIX_SHARD_END_CASES_AND_COUNTS_PASS',shard,packet['scenes'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);main(p.parse_args().shard)
