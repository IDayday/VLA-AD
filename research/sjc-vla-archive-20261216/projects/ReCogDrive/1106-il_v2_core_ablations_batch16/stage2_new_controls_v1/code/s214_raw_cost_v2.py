"""Same main raw-image protocol; first predeclared random construction seed only."""
from s215_common_v1 import *
import argparse,copy,inspect,textwrap
sys.path.insert(0,str(B16/'code'))
import deployment_amended_v1 as original
original.D=ROOT/'random_raw_cost_v2'

def prepare(a):
    spec=read(a.spec)
    if not spec.get('official_nav2'):
        original.prepare(a);return
    source=read(ROOT/'resources/S213_LIBRARIES_V1.json')['libraries'][0];lib=read(source)
    assert lib['construction_seed']==2026110881
    native=ROOT/'S214_native_random/C2026110881'
    assert read(native/'ACCEPTANCE.json')['official_Nav2_weights_and_coefficients']
    row=next(r for r in read(native/'formal/COMPLETE.json')['rows'] if r['population']=='TEST')
    import numpy as np
    name=spec['name'];out=original.D/name;out.mkdir(parents=True,exist_ok=False)
    frozen=out/'native_frozen';frozen.mkdir()
    weights=frozen/'weights.pt';weights.symlink_to(B16/'assets/official_nav2/drivor_Nav2_10epochs.pth')
    original.atomic(frozen/'evaluation/TEST/COMPLETE.json',dict(status='FROZEN_S214_OWN_NATIVE_RANDOM_TEST_CHOICES',
        result=row['result'],source=ref(native/'formal/COMPLETE.json')))
    bank=out/'FIXED_EXPERT_SHIFTS.npy';np.save(bank,np.load(lib['artifact']['path'])['delta'])
    baseline=read(B16/'resources/NEW_BASELINE.json')
    entry=dict(name=name,config=spec['config'],Base_only=False,scorer=dict(path=str(weights.absolute()),sha256=sha(weights)),auxiliary=baseline['auxiliary'],
        epoch=0,official_nav2=True,auxiliary_not_loaded=True,fixed_delta=ref(bank),
        fixed_delta_source=ref(source))
    panel=read(original.X/'deployment_final_v2/PROTOCOL.json')
    native_inputs=read(B16/'native_nav2_v1/INPUTS.json')['rows']
    for case in panel['cases']:
        raw=native_inputs[case['index']];assert raw['token']==case['token'] and raw['images'][0]==case['images'][0]
        case['images']=raw['images']
    panel.update(entries=[entry],raw_image_end_to_end=True,no_cached_scene_features=True,
        primary_card_predeclared=0,independent_single_card_replicas=16,specification=ref(a.spec),
        only_current_front=False,scoring_view='four',new_main_reference=ref(original.X/'deployment_final_v2/ACCEPTANCE.json'),
        first_random_seed_predeclared=True,zero_adaptation=True)
    original.atomic(out/'PROTOCOL.json',panel)
    print('S214_OWN_NATIVE_RANDOM_RAW_PROTOCOL_READY',flush=True)

def worker(a):
    original.setup_paths()
    import b13_deployment as kernel
    import deployment_internal_runtime_v2 as latent
    import deployment_nav2_runtime_v1 as native
    spec=read(a.spec);module=native if spec.get('official_nav2') else latent
    if spec.get('official_nav2'):
        native_source=textwrap.dedent(inspect.getsource(native.Runtime.run))
        old_line=next(line for line in native_source.splitlines() if 'nc,dac,ttc,ep,ddc,hc=' in line)
        indentation=old_line[:len(old_line)-len(old_line.lstrip())]
        native_source=native_source.replace(old_line,indentation+'from native_nav2_common_v1 import official_proxy; scores=official_proxy(logits)')
        namespace=dict(native.__dict__);exec(native_source,namespace);native.Runtime.run=namespace['run']
    sys.modules['b13_deployment_runtime']=module
    name=spec['name'];out=original.D/name;root=out/f'card{a.card:02d}';root.mkdir(parents=True,exist_ok=True)
    if not (root/'PROTOCOL.json').exists():(root/'PROTOCOL.json').symlink_to(out/'PROTOCOL.json')
    kernel.BASE=root;previous=kernel.setup
    kernel.setup=lambda label:previous('random_raw_cost/'+name+'/card'+str(a.card)+'/'+label)
    source=inspect.getsource(kernel.benchmark)
    if a.scope=='REAL16':source=source.replace("a.scope=='DSW'","a.scope in ['DSW','REAL16']")
    old="serr=float(abs(actual['scores'][0].numpy()-gold_scores[i]).max())"
    assert source.count(old)==1
    source=source.replace(old,"serr=finite_score_error(actual['scores'][0].numpy(),gold_scores[i])")
    def finite_score_error(actual,expected):
        import numpy as np
        # Official probability products can underflow: preserve that policy and
        # compare finite scores plus the exact signed-infinity pattern.
        assert np.array_equal(np.isneginf(actual),np.isneginf(expected))
        assert not np.isnan(actual).any() and not np.isnan(expected).any()
        good=np.isfinite(actual)&np.isfinite(expected)
        return float(abs(actual[good]-expected[good]).max()) if good.any() else 0.
    kernel.finite_score_error=finite_score_error;exec(source,kernel.__dict__)
    from types import SimpleNamespace
    kernel.benchmark(SimpleNamespace(name=name,scope=a.scope,variants=['batch_kv_overlap','fast'],internal_score_tolerance=.01))

def audit(a):
    original.audit(a)
    name=read(a.spec)['name'];target=original.D/name/'ACCEPTANCE.json'
    canonical=ROOT/'random_raw_cost_v1'/name/'ACCEPTANCE.json'
    assert not canonical.exists() and not canonical.is_symlink()
    canonical.symlink_to(target)
    save(original.D/name/'REFERENCE_PATH_CORRECTION_V2.json',dict(status='PASS_OWN_RANDOM_LIBRARY_REFERENCE_PATH_AND_RAW_COST',
        acceptance=ref(target),old_failed_protocol_preserved=True,
        reason='Resolving the checkpoint symlink before locating sibling TEST evaluation selected the old main-library reference',
        fix='Keep the private checkpoint alias path; verify its actual weight SHA separately',
        model_input_choice_and_scoring_protocol_unchanged=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','launch','audit']);p.add_argument('--spec',required=True)
    p.add_argument('--card',type=int,default=0);p.add_argument('--scope',default='formal');a=p.parse_args()
    original.__file__=__file__;original.worker=worker
    if a.action in ['prepare','worker','audit']:globals()[a.action](a)
    else:getattr(original,a.action)(a)
