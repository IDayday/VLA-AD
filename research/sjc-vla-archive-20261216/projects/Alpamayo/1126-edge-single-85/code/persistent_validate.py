"""Test 32 simultaneous official score workers against raw matched outputs during independent GPU inference."""
import sys
import numpy as np
import pandas as pd
from checkpoint import TASK,read,save,digest,now
from native_cohorts import REC,SEEDS
from persistent_launch import EXEC,WORK
from persistent_full import FINAL,KEYS,run

def prepare():
    cases=[]
    for part in ('part-00','part-01'):
        cases.extend(read(REC/'cohorts/native384'/(part+'.json')))
    assert len(cases)==len({x['token'] for x in cases}) and len(cases)>320
    cases.sort(key=lambda c:(c['log_name'],c['frame_index']))
    for label,data in [('score',cases),('observation',[{k:c[k] for k in KEYS} for c in cases])]:
        f=EXEC/f'pipeline-pilot-{label}-locators.json'
        if f.exists():assert read(f)==data
        else:save(f,data);f.chmod(0o444)
def validate(reuse=False):
    if reuse:
        rc=read(WORK/'pipeline-pilot/COMPUTED.json')
        assert rc['status']=='accepted' and rc['name']==FINAL and rc['seeds']==SEEDS and rc['cpu_score_processes']==32
    else:
        run(FINAL,pilot=True)
    pilot=WORK/'pipeline-pilot';original=TASK/'work/native384'/FINAL
    pred_refs={p.stem:p for part in ('part-00','part-01') for p in (original/part/'predictions').glob('*.json')}
    errs=[]
    for token,ref in pred_refs.items():
        a=read(pilot/'predictions'/(token+'.json'));b=read(ref)
        assert a['seeds']==b['seeds']==SEEDS and a['archive']==b['archive']
        errs.append(float(np.abs(np.asarray(a['plans'])-np.asarray(b['plans'])).max()))
    assert max(errs)==0
    differences={}
    for v in (1,2):
        a=pd.concat([pd.read_pickle(f) for f in sorted((pilot/f'scores-v{v}').glob('block-*.pkl'))]).set_index(['token','seed']).sort_index()
        b=pd.concat([pd.read_pickle(f) for part in ('part-00','part-01') for f in sorted((original/part).glob(f'v{v}-r*.pkl'))]).set_index(['token','seed']).sort_index()
        assert a.index.equals(b.index) and set(a.columns)==set(b.columns)
        errors={}
        for col in a.columns:
            if pd.api.types.is_numeric_dtype(a[col]):
                np.testing.assert_array_equal(a[col],b[col])
                finite=np.abs(a[col].to_numpy(dtype=float)-b[col].to_numpy(dtype=float));errors[col]=float(np.nanmax(finite)) if np.isfinite(finite).any() else 0.
            elif isinstance(a[col].iloc[0],np.ndarray):
                x,y=np.stack(a[col].to_numpy()),np.stack(b[col].to_numpy())
                if col=='ego_simulated_states':
                    np.testing.assert_allclose(x,y,rtol=0,atol=1e-12,equal_nan=True)
                else:np.testing.assert_array_equal(x,y)
                errors[col]=float(np.nanmax(np.abs(x-y)))
            else:
                assert a[col].equals(b[col]),col
        if v==2:
            sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
            from score import runtime
            runtime(2)
            from aggregate import official_v2
            final_diff=[]
            for seed in SEEDS:
                left=official_v2(a.reset_index().query('seed==@seed').copy())[0].set_index('token').sort_index()
                right=official_v2(b.reset_index().query('seed==@seed').copy())[0].set_index('token').sort_index()
                assert left.index.equals(right.index)
                for field in ('score','two_frame_extended_comfort'):
                    np.testing.assert_array_equal(left[field],right[field])
                    final_diff.append(float(np.nanmax(np.abs(left[field]-right[field]))))
            errors['final_score_and_extended_comfort']=max(final_diff)
        differences[v]=dict(rows=len(a),max_metric_difference=max(value for k,value in errors.items() if k!='ego_simulated_states'),fields=errors)
    fits=read(pilot/'SCORE-WORKERS.json');assert fits['unique_v1']==fits['unique_v2']==16
    receipt=read(pilot/'COMPUTED.json')
    assert receipt['score_and_gpu_overlapped'] and receipt['scenes']==len(errs)
    save(EXEC/'PIPELINE-VALIDATED.json',dict(status='accepted',utc=now(),tune_scenes=len(errs),seeds=SEEDS,physical_ppus=16,
        preexisting_observations=receipt['already_computed_reference_scenes'],max_abs_trajectory_difference=max(errs),
        score_workers_per_protocol=[fits['unique_v1'],fits['unique_v2']],measured_peak_active_scoring=fits['maximum_actively_scoring'],
        per_protocol=differences,overlap=receipt['score_and_gpu_overlapped'],compute=digest(pilot/'COMPUTED.json')))
if __name__=='__main__':
    prepare() if sys.argv[1]=='prepare' else validate(reuse=sys.argv[1]=='verify-existing')
