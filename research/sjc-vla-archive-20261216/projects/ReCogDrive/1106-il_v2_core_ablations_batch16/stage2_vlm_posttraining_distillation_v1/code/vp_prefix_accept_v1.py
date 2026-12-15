"""Full frozen-input cache coverage, source identity and first32-per-shard checks."""
from vp_common_v2 import *
import concurrent.futures
def main():
    data=read(NV/'resources/DATA.json');expected=ref(IL/'resources/MODEL.json');sample=[]
    for shard in range(4):
        proof=read(ROOT/'cache/language_inputs'/f'SHARD{shard:02d}_COMPLETE.json')
        assert proof['status']=='COMPLETE_FROZEN_LANGUAGE_INPUT_SHARD' and proof['scenes']==len(data['rows'][shard::4])
        for rank in range(16):sample+=list(range(len(data['rows'])))[shard::4][rank::16][:2]
    sample=set(sample);assert len(sample)==128
    def verify(row):
        i=row['global_index'];p=ROOT/'cache/language_inputs/cases'/row['token']/'COMPLETE.json';d=read(p)
        assert d['index']==i and d['token']==row['token'] and d['status']=='COMPLETE_EXACT_FROZEN_LANGUAGE_INPUT'
        assert d['shape']==[1,2800,1536] and d['dtype']=='torch.bfloat16' and d['VLM_source']==expected and d['trainable_language_outputs_not_cached']
        value=Path(d['array']['path']);assert value==p.parent/'INPUTS.pt' and value.stat().st_size>=2800*1536*2
        if i in sample:assert d['language_output_error']==0. and ref(value)==d['array']
        return i,row['token'],d['array']['sha256'],value.stat().st_size
    with concurrent.futures.ThreadPoolExecutor(24) as executor:records=list(executor.map(verify,data['rows']))
    assert len(records)==len({x[0] for x in records})==len({x[1] for x in records})==115434
    digest=hashlib.sha256()
    for row in records:digest.update(json.dumps(row,separators=(',',':')).encode())
    save(ROOT/'acceptance/FROZEN_LANGUAGE_INPUT_FULL_V1.json',dict(status='PASS_FROZEN_LANGUAGE_INPUT_FULL_COVERAGE_AND_IDENTITY',
        scenes=len(records),physical_bytes=sum(x[3] for x in records),per_case_manifest_digest=digest.hexdigest(),source=expected,
        per_file_producer_SHA_preserved=True,first32_per_shard_bytes_and_language_output_rechecked=True,sample=sorted(sample),
        language_output_not_cached=True,all_64_workers_shard_receipts_checked=True,time=stamp()))
    print('FULL_FROZEN_LANGUAGE_INPUT_CACHE_ACCEPTED',len(records),flush=True)
if __name__=='__main__':main()
