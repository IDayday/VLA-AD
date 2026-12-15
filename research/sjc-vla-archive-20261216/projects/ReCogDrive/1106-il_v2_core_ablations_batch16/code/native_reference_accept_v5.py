"""Accept all raw native-reference replicas using the documented summary API."""
from pathlib import Path
import sys,json,hashlib
R=Path(__file__).resolve().parents[1];X=R.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
sys.path[:0]=[str(R/'frozen/train_v1'),str(X/'frozen/performance_v1')]
import b13_multi_deployment as kernel
from b13_deployment_summary import summarize
from types import SimpleNamespace
out=R/'deployment_native_reference_v3';kernel.folder=lambda _:out/'card00'
kernel.audit(SimpleNamespace(branch='IL_v2',name='IL_NATIVE_ACTUAL_K32'))
rows=[]
for rank in range(16):
    folder=out/f'card{rank:02d}/formal/IL_NATIVE_ACTUAL_K32'
    d=json.loads((folder/'COMPLETE.json').read_text())
    assert d['scenes']==128 and d['requests']==640 and d['raw_JPEG_decode_every_request'] and not d['feature_cache_input']
    record,raw=summarize(folder)
    rows.append(dict(card=rank,primary=rank==0,summary=record,hardware=d['hardware']))
target=R/'accepted/A7_NATIVE_RAW_PERFORMANCE.json';assert not target.exists()
target.write_text(json.dumps(dict(status='PASS_B16_NATIVE_A7_RAW_PERFORMANCE',rows=rows,primary_card_predeclared=0,source_images_not_feature_cache=True,selected_S0_trajectory_not_regenerated=True,only_S0_timed_not_five_evaluation_noise_seeds=True),indent=2)+'\n')
print('NATIVE_A7_RAW_COST_ACCEPTED',flush=True)
