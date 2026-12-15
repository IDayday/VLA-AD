"""Independent real GT extraction and frozen source audit, before training."""
from native_common_v1 import *
import argparse,collections,concurrent.futures,pickle,lzma,ast,inspect

def sources():
    setup('source_audit');import numpy as np,torch
    from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
    local=Path(inspect.getfile(ReCogDriveDiffusionPlanner));official=ROOT/'source_audit/official_recogdrive_diffusion_planner.py'
    def nodes(p):
        tree=ast.parse(p.read_text());return {n.name:n for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='ReCogDriveDiffusionPlanner' for n in c.body if isinstance(n,ast.FunctionDef)}
    a,b=nodes(local),nodes(official);methods=['forward','forward_grpo','sample_chain','get_logprobs','p_mean_variance','norm_odo','denorm_odo','sample_time']
    eq={k:ast.dump(a[k],include_attributes=False)==ast.dump(b[k],include_attributes=False) for k in methods}
    assert all(eq.values()),eq
    teacher=B13/'stage4_v2/behavior_teacher/COMPLETE.json';d=read(teacher);assert ref(d['weights']['path'])==d['weights']
    weight=torch.load(d['weights']['path'],map_location='cpu',weights_only=False)
    cfg=weight['config'];cfg.tune_projector=True;cfg.tune_diffusion_model=True;cfg.grpo=False
    head=ReCogDriveDiffusionPlanner(cfg);head.load_state_dict(weight['state'],strict=True)
    trainable=[dict(name=k,shape=list(p.shape),parameters=p.numel()) for k,p in head.named_parameters() if p.requires_grad]
    assert head.feature_encoder.weight.requires_grad and not any(p.requires_grad for p in head.eta.parameters())
    meta=read(NV/'resources/DATA.json');train=set(meta['indices']['TRAIN']);held={meta['rows'][i]['session'] for p in ['TUNE','TEST'] for i in meta['indices'][p]}
    old=B13/'stage5_synthetic_rl/resources/source_v2/DATA32.json';sd=read(old);audit=read(old.with_name('SYN_RL_DATA_AUDIT.json'))
    assert not audit['failure_only'] and not audit['GT_qualified_only'] and sd['real_TUNE_TEST_source_overlap']==0 and 'no Base/GT-quality selection' in sd['selection']
    by={meta['rows'][i]['token']:i for i in train};rows=[]
    # All 32768 previously source-uniform draws, never outcome-screened.
    assert len(sd['TRAIN'])==32768 and len({r['sample_id'] for r in sd['TRAIN']})==32768
    for row in sd['TRAIN']:
        assert row['source_token'] in by;session=meta['rows'][by[row['source_token']]]['session'];assert session not in held
        rows.append(dict(row,domain='SYNTHETIC',session=session,identity='SYN|'+row['sample_id']))
    save(ROOT/'manifests/SOURCE_AUDIT_V1.json',dict(status='PASS_NATIVE_METHOD_AND_SOURCE_IDENTITIES',official=ref(official),local=ref(local),method_AST_equality=eq,
       IL_model=ref(IL/'resources/MODEL.json'),IL_head=ref(teacher),trainable=trainable,trainable_parameters=sum(r['parameters'] for r in trainable),
       VLM_frozen=True,projector_trainable=True,no_post384_cache_for_training=True,reference_boundary='Frozen original IL head including its own projector consumes identical pre1536 inputs',
       synthetic_source=ref(old),synthetic_audit=ref(old.with_name('SYN_RL_DATA_AUDIT.json')),synthetic_scenes=len(rows),
       synthetic_unique_source_tokens=len({r['source_token'] for r in rows}),synthetic_selection='Source-uniform, no outcome filter; full existing32768',
       groups=['IL_HARD_REPLAY','IL_REAL_NATURAL','IL_REAL_SIM','GRPO_HARD_REPLAY','GRPO_REAL_NATURAL','GRPO_REAL_SIM'],training_seed=SEED,evaluation_noises=list(range(5))))
    save(ROOT/'manifests/SYNTHETIC_SOURCE_V1.json',dict(status='FROZEN_NATIVE_SYNTHETIC_SOURCES',rows=rows,selection_uses_TEST=False))
    print('NATIVE_SOURCE_AND_METHOD_AUDIT_PASS',len(rows),sum(r['parameters'] for r in trainable),flush=True)

def real_log(job):
    setup('real_gt/'+str(os.getpid()));import numpy as np
    from navsim.common.dataclasses import Scene,SensorConfig
    raw=pickle.loads(Path(job[0]).read_bytes());out=[]
    for row in job[1]:
        f=row['frame_index'];assert raw[f]['token']==row['token']
        scene=Scene.from_scene_dict_list(raw[f-3:f+9],None,4,8,SensorConfig.build_no_sensors())
        gt=np.asarray(scene.get_future_trajectory(8).poses,np.float32);assert gt.shape==(8,3) and np.isfinite(gt).all()
        out.append((row['global_index'],gt))
    return out

def real_gt(workers):
    setup('real_gt_parent');import numpy as np,multiprocessing
    meta=read(NV/'resources/DATA.json');jobs=collections.defaultdict(list)
    for row in meta['rows']:jobs[row['raw_path']].append(row)
    gt=np.full((115434,8,3),np.nan,np.float32);count=0
    with concurrent.futures.ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for values in pool.map(real_log,list(jobs.items())):
            for i,v in values:assert np.isnan(gt[i]).all();gt[i]=v
            count+=len(values);progress(count,115434,'native_real_valid_GT')
    assert count==115434 and np.isfinite(gt).all()
    artifact=atomic_npy(ROOT/'cache/REAL_GT.npy',gt)
    save(ROOT/'acceptance/REAL_GT_V1.json',dict(status='PASS_FULL_NATIVE_REAL_GT',scenes=count,array=artifact,source=ref(NV/'resources/DATA.json'),official_Scene_get_future_trajectory=True,no_teacher_or_oracle_targets=True))
    print('FULL_REAL_NATIVE_GT_READY',count,flush=True)

def synthetic(workers):
    setup('synthetic_input_audit');import numpy as np,torch
    rows=read(ROOT/'manifests/SYNTHETIC_SOURCE_V1.json')['rows'];base=B13/'stage5_synthetic_rl/native_recipe/inputs/synthetic/cases'
    def one(r):
        p=base/hashlib.sha256(r['sample_id'].encode()).hexdigest()[:24]/'COMPLETE.json';d=read(p)
        assert d['sample_id']==r['sample_id'] and d['shape'][-1]==1536 and d['maximum_post384_error']<1e-6
        # GT is an actual scenario trajectory target, not claimed recorded human.
        with np.load(d['small']['path']) as z:
            gt=z['GT'];aux=z['aux'];mask=z['mask'];assert gt.shape==(8,3) and aux.shape==(24,) and np.isfinite(gt).all() and np.isfinite(aux).all()
        h=np.load(d['hidden']['path'],mmap_mode='r');assert tuple(h.shape)==tuple(d['shape']) and h.dtype in [np.dtype('uint16'),np.dtype('float32')]
        assert len(mask)==h.shape[0]
        return dict(sample_id=r['sample_id'],source=p.as_posix(),hidden=d['hidden'],small=d['small'],shape=d['shape'],transplanted_GT=True)
    result=[]
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for item in pool.map(one,rows):
            result.append(item)
            if len(result)%128==0:progress(len(result),len(rows),'native_synthetic_pre1536_GT_support')
    save(ROOT/'acceptance/SYNTHETIC_INPUTS_V1.json',dict(status='PASS_NATIVE_SYNTHETIC_PRE1536_AND_TARGETS',scenes=len(result),records=result,
      no_outcome_selection=True,GT_is_transplanted_scenario_supervision_not_human_record=True,reward_requires_explicit_SYNTHETIC_rules=True))
    print('NATIVE_SYNTHETIC_EXACT_INPUTS_READY',len(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['sources','real_gt','synthetic']);p.add_argument('--workers',type=int,default=16);a=p.parse_args()
    {'sources':sources,'real_gt':lambda:real_gt(a.workers),'synthetic':lambda:synthetic(a.workers)}[a.mode]()
