"""Score only the held B clean tokens that have the unchanged native TRAIN metric cache."""

from pathlib import Path
import os
import subprocess
import sys

from gtrs_teacher_source import TASK, digest, read, verify, write
sys.path.insert(0,str(TASK/'src'))
import score_navsim as native

B=TASK/'runtime/edge-external/executed-readout-training/official/source-B'


def run():
    info=read(B/'matched-geometry.json')
    cohort=native.load_cohort(native.BINDING.read_bytes(),'TRAIN')
    population=set(info['same_clean_recordings'])
    common=sorted(population&set(cohort))
    excluded=sorted(population-set(common))
    if not common or len(population)!=info['source_population']:
        raise ValueError('Empty common original native TRAINVAL source cohort')
    work=B/'native-clean-v1-intersection'
    work.mkdir(exist_ok=True)
    native_out=work/'native'
    result={}
    for name,sha in info['clean_commands'].items():
        old=B/f'{name}-clean.json'
        verify(old,sha)
        value=read(old)
        if set(value)!=population:
            raise ValueError('Wrong original source action population')
        path=work/f'{name}.json'
        write(path,{token:value[token] for token in common})
        result[name]=digest(path)
    if not native_out.exists():
        cmd=[sys.executable,'-Bu','src/score_policies.py','--split','TRAIN','--protocol','v1','--smoke',
             '--workers','12','--verify-scenes','8','--output',str(native_out)]
        for name in result:
            cmd+=['--predictions',f'{name}={work/name}.json']
        subprocess.run(cmd,cwd=TASK,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True)
    certificate=read(native_out/'complete.json')
    if certificate['scenes']!=len(common) or {k:v['sha256'] for k,v in certificate['predictions'].items()}!=result:
        raise ValueError('Official source subset mismatches identical original predictions')
    write(B/'native-clean-v1-verified.json',{'scored_real_clean_tokens':len(common),'fixed_physical_clean_pairs':len(population),
       'recordings':len({info['same_clean_recordings'][k] for k in common}),'native':str(native_out/'complete.json'),
       'official_manifest_sha256':digest(native.BINDING),'native_sha256':digest(native_out/'complete.json'),
       'view_binding':digest(B/'matched-geometry.json'),'scored_clean':common,'excluded_without_train_metric_cache':excluded,
       'native_official_v1':{name:v['value'] for name,v in certificate['models'].items()},
       'clean_only':'Fixed paired cache intersection. Actual simulated displaced input has geometric validation only.'})
    print(len(common),len(excluded),{name:v['value'] for name,v in certificate['models'].items()},flush=True)

if __name__=='__main__':
    run()
