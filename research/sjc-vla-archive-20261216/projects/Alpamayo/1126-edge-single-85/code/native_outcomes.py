"""Distinguish an unproduced native trajectory from the valid single trajectory for each requested seed."""
import numpy as np

NO_TOKEN='No <traj_future_start> token found in generated rows [0]. Increase max_generation_length or check the prompt and checkpoint tokenizer.'
def produced(row,seeds):
    assert row['seeds']==seeds and row['candidate_count']==1
    assert len(row['plans'])==len(seeds)
    absent={int(m['seed']) for m in row.get('native_no_output',[])}
    assert absent<=set(seeds) and all(m['error']==NO_TOKEN for m in row.get('native_no_output',[]))
    ok_seeds=[];plans=[]
    for s,p in zip(seeds,row['plans']):
        if s in absent:
            assert p is None
        else:
            arr=np.asarray(p)
            assert arr.shape==(8,3) and np.isfinite(arr).all()
            plans.append(p);ok_seeds.append(s)
    if absent:assert row['generated_candidate_count_by_seed']==[int(s not in absent) for s in seeds]
    return dict(row,seeds=ok_seeds,plans=plans),absent
