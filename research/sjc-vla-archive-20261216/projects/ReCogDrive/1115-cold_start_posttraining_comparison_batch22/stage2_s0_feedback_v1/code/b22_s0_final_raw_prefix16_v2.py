"""True16 output-layout gate, using only TUNE images before TEST is permitted."""
from b21_common_v1 import *
import subprocess


def main():
    import numpy as np
    assert read(ROOT/'engineering/FINAL_RAW_PREFIX_DSW_V1.json')['status']=='PASS_B21_FINAL_INPUT_PREFIX_DSW_ONLY_TUNE_IMAGES'
    output=ROOT/'engineering/final_raw_prefix_actual16_v1'
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_s0_final_raw_prefix_v2.py'),'pool',
        '--output',str(output),'--engineering','--limit','32','--processes','2'],check=True)
    proof=read(output/'COMPLETE.json');assert proof['scenes']==32 and proof['cost']['devices']==16
    reference=read(ROOT/'shared_prefix/raw_v2/COMPLETE.json');mapping=np.load(reference['mapping'],mmap_mode='r')
    errors={k:0. for k in ['z','aux','scene','ego']};count=0
    for directory in proof['shards']:
        directory=Path(directory);row=read(directory/'COMPLETE.json')
        for position,index in enumerate(row['indices']):
            rank,offset=map(int,mapping[index]);source=Path(reference['shards'][rank])
            for key in errors:
                a=np.load(directory/(key+'.npy'),mmap_mode='r')[position];b=np.load(source/(key+'.npy'),mmap_mode='r')[offset]
                errors[key]=max(errors[key],float(abs(a-b).max()))
            assert np.array_equal(np.load(directory/'mask.npy',mmap_mode='r')[position],np.load(source/'mask.npy',mmap_mode='r')[offset]);count+=1
    assert count==32 and max(errors.values())<2e-4
    save(ROOT/'engineering/FINAL_RAW_PREFIX_REAL16_V1.json',dict(status='PASS_B21_FINAL_RAW_PREFIX_ACTUAL16_LAYOUT_AND_PARITY',
        time=stamp(),scenes=count,GPUs=16,maximum_errors=errors,no_TEST_images_read=True,no_G5_calls=True,reference=ref(output/'COMPLETE.json')))
    print('B21_FINAL_RAW_PREFIX_ACTUAL16_PARITY',errors,flush=True)


if __name__=='__main__':main()
