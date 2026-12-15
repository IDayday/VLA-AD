"""Restore each chosen language update, projector, native G and own dynamic contexts."""
from b19_common import *
import argparse,copy,dataclasses

def export(branch):
    setup('stage2/export/'+branch)
    import torch,numpy as np
    from model.recogdrive_diffusion_planner import GRPOConfig
    root=branch_root(branch);chosen=read(root/'base/SOURCE_SELECTION_V1.json')['chosen']
    assert ref(chosen['weights']['path'])==chosen['weights']
    payload=torch.load(chosen['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    cfg=read(chosen['config']['path']);expected=dict(cfg)
    if cfg['kind']=='HT':
        proof=read(VLM_SOURCE/'acceptance/HT_CALIBRATION_V1.json');expected.update(lambda_T=proof['lambda_T'],lambda_HT_requires_calibration=False)
    assert expected=={k:v for k,v in payload['config'].items() if k!='continuation_tail'}
    original=read(B13/'stage4_v2/behavior_teacher/COMPLETE.json')
    saved=torch.load(original['weights']['path'],map_location='cpu',weights_only=False)
    state={k:v.clone() for k,v in saved['state'].items()};updates={}
    for name,v in payload['actor'].items():
        if not name.startswith('head.'):continue
        key=name.removeprefix('head.');assert key in state and state[key].shape==v.shape
        state[key]=v.clone();updates[key]=dict(shape=list(v.shape),changed=not torch.equal(v,saved['state'][key]))
    assert updates['feature_encoder.weight']['changed']
    if not cfg['joint_head']:assert set(updates)=={'feature_encoder.weight','feature_encoder.bias'}
    headcfg=copy.deepcopy(saved['config']);headcfg.grpo=False;headcfg.tune_projector=True;headcfg.tune_diffusion_model=True
    overrides={k:v for k,v in dataclasses.asdict(GRPOConfig()).items() if k not in ['metric_cache_path','reference_policy_checkpoint','scorer_config']}
    path=root/'base/NATIVE_G.pt';assert not path.exists();torch.save(dict(state=state,config=headcfg,native_runtime_overrides=overrides,source_actor=chosen['weights']),path)
    identity=dict(status='READY_B19_OWN_POSTTRAINED_NATIVE_G',branch=branch,weights=ref(path),source_language_actor=chosen['weights'],
        source_configuration=chosen['config'],source_selection=ref(root/'base/SOURCE_SELECTION_V1.json'),
        original_VLM_unchanged=False,language_updated=True,projector_updated_and_included=True,joint_head=cfg['joint_head'],
        native_runtime_overrides=overrides,exported_head_updates=updates,language_precision='source BF16 forward; original FP32 adapters or masters retained without merging')
    save(root/'base/COMPLETE.json',identity)
    ctx=root/'baseline_context';(ctx/'scores').mkdir(parents=True,exist_ok=True);populations={}
    meta=read(NV/'resources/DATA.json')
    for pop,source in chosen['full_population_sources'].items():
        assert ref(source['path'])==source;d=read(source['path']);assert d['exact_actual_policy_joint_EC']
        assert d['source_model']==chosen['source_model']
        values=np.load(d['result']['path']);assert values.shape==(len(meta['indices'][pop]),5)
        assert abs(float(values.mean())-chosen[pop])<1e-9
        parent=Path(source['path']).parent;target=ctx/'scores'/pop;assert not target.exists() and not target.is_symlink()
        target.symlink_to(parent/'metric/cases',target_is_directory=True)
        populations[pop]=dict(summary=source,root=str(parent),scores=d['result'],CSVs=d['CSVs'],indices=meta['indices'][pop])
    save(ctx/'resources/MODEL.json',identity)
    save(root/'base/BASELINE.json',dict(status='PASS_B19_REUSED_OWN_FULL_NATIVE_BASELINE',model=ref(root/'base/COMPLETE.json'),
        populations=populations,cached_predictions_unchanged=True,fixed_neighbors_are_this_updated_Base=True))
    print('B19_S2_FULL_LANGUAGE_ACTOR_AND_G_EXPORTED',branch,chosen['experiment'],flush=True)

def cases(branch):
    # Identical official failure/context selection to the accepted first stage.
    from b19_prepare_cases_v1 import cases as make
    make(branch)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);p.add_argument('--action',choices=['export','cases'],required=True);a=p.parse_args()
    globals()[a.action](a.branch)
