"""New-layout smoke on TUNE images only, no TEST or output-score access."""
from b21_common_v1 import *
import subprocess

def main():
    import numpy as np
    out=ROOT/'engineering/final_raw_prefix_dsw_v1'
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_s0_final_raw_prefix_v2.py'),'pool',
        '--output',str(out),'--engineering','--dsw','--limit','4','--processes','1'],check=True)
    d=read(out/'COMPLETE.json');reference=read(ROOT/'shared_prefix/raw_v2/COMPLETE.json')
    mapping=np.load(reference['mapping'],mmap_mode='r');errors={k:0. for k in ['z','aux','scene','ego']}
    for directory in d['shards']:
        p=Path(directory);proof=read(p/'COMPLETE.json')
        for offset,index in enumerate(proof['indices']):
            rank,row=map(int,mapping[index]);old=Path(reference['shards'][rank])
            for k in errors:
                a=np.load(p/(k+'.npy'),mmap_mode='r')[offset];b=np.load(old/(k+'.npy'),mmap_mode='r')[row]
                errors[k]=max(errors[k],float(abs(a-b).max()))
            assert np.array_equal(np.load(p/'mask.npy',mmap_mode='r')[offset],np.load(old/'mask.npy',mmap_mode='r')[row])
    assert max(errors.values())<2e-4,errors
    save(ROOT/'engineering/FINAL_RAW_PREFIX_DSW_V1.json',dict(status='PASS_B21_FINAL_INPUT_PREFIX_DSW_ONLY_TUNE_IMAGES',
        time=stamp(),new_layout=True,GPUs=1,scenes=4,maximum_errors=errors,source=ref(out/'COMPLETE.json')))
    print('B22_S0_FINAL_PREFIX_DSW_PASS',errors,flush=True)

if __name__=='__main__':main()
