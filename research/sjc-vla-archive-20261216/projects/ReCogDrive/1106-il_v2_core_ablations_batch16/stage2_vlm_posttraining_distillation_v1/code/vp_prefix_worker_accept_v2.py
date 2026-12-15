"""Explicit 64-worker receipt accounting supplements the complete case audit."""
from vp_common_v2 import *
def main():
    source=ROOT/'acceptance/FROZEN_LANGUAGE_INPUT_FULL_V1.json';d=read(source)
    assert d['status']=='PASS_FROZEN_LANGUAGE_INPUT_FULL_COVERAGE_AND_IDENTITY' and d['scenes']==115434
    rows=read(NV/'resources/DATA.json')['rows'];workers=[]
    for shard in range(4):
        for rank in range(16):
            p=ROOT/'cache/language_inputs/workers'/f'shard{shard:02d}_rank{rank:02d}_COMPLETE.json';proof=read(p)
            count=len(rows[shard::4][rank::16]);assert proof['status']=='COMPLETE_LANGUAGE_INPUT_SHARD_RANK' and proof['scenes']==count
            workers.append(dict(shard=shard,rank=rank,scenes=count,source=ref(p)))
    assert sum(x['scenes'] for x in workers)==115434
    save(ROOT/'acceptance/FROZEN_LANGUAGE_INPUT_FULL_V2.json',dict(status='PASS_FROZEN_LANGUAGE_INPUT_FULL_COVERAGE_AND_IDENTITY',
        full_case_audit=ref(source),workers=workers,scenes=115434,all_64_individual_worker_receipts_explicitly_rechecked=True,
        clarification='V1 rechecked full case metadata and four parent shard receipts; V2 also explicitly reads every subordinate worker receipt',time=stamp()))
    print('FULL_FROZEN_INPUT_64_WORKER_ACCOUNTING_PASS',flush=True)
if __name__=='__main__':main()
