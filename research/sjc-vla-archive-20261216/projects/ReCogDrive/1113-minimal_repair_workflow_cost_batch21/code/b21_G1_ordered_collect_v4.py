"""Preserve all own endpoints; restore the frozen core's declared pair row order."""
from b21_common_v1 import *
import resource


def main():
    import numpy as np
    from b21_pair_worker_v2 import artifact
    start=time.perf_counter();cpu=time.process_time()
    initial=read(ROOT/'manifests/GT_INITIAL_COMPLETE_V1.json')
    warm=read(ROOT/'G1_FULL_REFERENCE/GT_warm_v1/COMPLETE.json')
    assert warm['attempted']==1557 and warm['new_qualified']==17
    selected=[r for r in initial['rows']+warm['rows'] if r['high_quality']]
    assert len(selected)==2386
    by_index={r['case']['global_index']:r for r in selected};assert len(by_index)==2386
    spec=read(REPRO/'METHOD_SPEC.json')
    original=read(spec['artifacts']['paired_data_manifest']['path'])
    order=[r['global_index'] for r in original['rows']]
    assert set(order)==set(by_index)
    base=[];teacher=[];delta=[];cases=[];sources=[]
    for index in order:
        row=by_index[index];proof=read(row['source']['path'])
        cap=read(proof['best']['path']);z=np.load(cap['selected_artifact']['path'])
        b=z['base_mean'].astype(np.float64);v=z['effective_delta'].astype(np.float64)
        base.append(b);teacher.append(b+v);delta.append(v)
        cases.append(row['case']);sources.append(row['source'])
    arrays=dict(base=np.asarray(base),teacher=np.asarray(teacher),delta=np.asarray(delta),indices=np.asarray(order,np.int64))
    for key,expected in spec['paired_array_content'].items():
        assert hashlib.sha256(np.ascontiguousarray(arrays[key]).tobytes()).hexdigest()==expected['sha256'],key
    # The failed earlier attempt remains untouched, including its differently
    # ordered PAIRS.npz. This final manifest references a new immutable artifact.
    pack=artifact(ROOT/'G1_FULL_REFERENCE/pairs/v4/PAIRS.npz',**arrays)
    save(ROOT/'G1_FULL_REFERENCE/pairs/PAIRS.json',dict(status='READY_B21_OWN_QUALIFIED_PAIRS',time=stamp(),
        group='G1_FULL_REFERENCE',pairs=len(cases),rows=cases,sources=sources,artifact=pack,
        only_TRAIN=True,initial_only=False,G1_exact_archived_array_contents=True,
        qualification='actual conditional S0>90 AND positive population marginal',
        preserved_failed_attempt=str(ROOT/'G1_FULL_REFERENCE/pairs/PAIRS.npz'),
        correction='original frozen manifest order; all values reconstructed from own measured endpoints',
        no_optimization_or_selection_repeated=True,no_old_teacher_values_substituted=True,
        cost=dict(wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,GPU_count=0)))
    print('B21_G1_ALL_ARRAY_CONTENTS_MATCH_FROZEN_CORE',len(cases),flush=True)


if __name__=='__main__':main()
