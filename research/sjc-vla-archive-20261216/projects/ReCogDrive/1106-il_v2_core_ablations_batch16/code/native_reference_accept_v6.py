"""Audit primary true scores once; verify all identical replica outputs explicitly."""
from pathlib import Path
import sys,json,hashlib,inspect,collections
import numpy as np
R=Path(__file__).resolve().parents[1];X=R.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
sys.path[:0]=[str(R/'frozen/train_v1'),str(X/'frozen/performance_v1')]
from b13_deployment_summary import summarize,union_length
out=R/'deployment_native_reference_v3';primary=out/'card00/formal/IL_NATIVE_ACTUAL_K32'
acceptance=json.loads((primary/'ACCEPTANCE.json').read_text())
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
# The historical summary API requires per-card true-score audit files. Here
# all output arrays are bit-identical to the independently scored primary.
# Summarize each card's OWN timings; retain the primary score audit as its source.
code=inspect.getsource(summarize).replace("acceptance=read(folder/'ACCEPTANCE.json');d=read(acceptance['latency']['path'])","acceptance=read(primary/'ACCEPTANCE.json');d=read(folder/'COMPLETE.json')").replace("source=ref(folder/'ACCEPTANCE.json')","source=ref(folder/'COMPLETE.json'),true_score_source=ref(primary/'ACCEPTANCE.json')")
exec(compile(code,'<private replica summary adapter>','exec'))
base=np.load(primary/'VALIDATION_TRAJECTORIES.npz');rows=[]
for rank in range(16):
    folder=out/f'card{rank:02d}/formal/IL_NATIVE_ACTUAL_K32';d=read(folder/'COMPLETE.json')
    assert d['scenes']==128 and d['requests']==640 and d['raw_JPEG_decode_every_request'] and not d['feature_cache_input']
    z=np.load(folder/'VALIDATION_TRAJECTORIES.npz');assert set(z.files)==set(base.files)
    for key in base.files:assert np.array_equal(z[key],base[key]),(rank,key)
    record,example=summarize(folder);rows.append(dict(card=rank,primary=rank==0,summary=record,hardware=d['hardware'],all_validation_arrays_bit_identical_to_scientifically_audited_card0=True))
target=R/'accepted/A7_NATIVE_RAW_PERFORMANCE.json';assert not target.exists()
target.write_text(json.dumps(dict(status='PASS_B16_NATIVE_A7_RAW_PERFORMANCE',rows=rows,primary_card_predeclared=0,source_images_not_feature_cache=True,selected_S0_trajectory_not_regenerated=True,only_S0_timed_not_five_evaluation_noise_seeds=True,scientific_audit=ref(primary/'ACCEPTANCE.json'),other_replicas='All indices, choices, five-noise trajectories and references bit-identical to primary; each has its own raw timing samples.'),indent=2)+'\n')
print('NATIVE_A7_RAW_COST_ACCEPTED',rows[0]['summary']['latency_ms'],flush=True)
