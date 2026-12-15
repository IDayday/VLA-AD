"""Conditional clean IL/PDMS E2E controls, anchored to its actual frozen bank.

No computation is started on import. Activation requires the accepted final grid.
The gate is the latest K8/16/32 final grid, not the superseded ALL12/E1 gate.
"""
from b13_common import *
import argparse,pickle,collections,copy

BASE=ROOT/'stage9_il_pdms_ablations'
GRID=ROOT/'stage4_il_v1_clean/workflow/USER_GRID_FINAL_ACCEPTANCE.json'


def test_value(model):return next(r['PDMS'] for r in model['rows'] if r['main'] and r['population']=='TEST')
def control(name):return BASE/'controls'/name
def spec(name):return read(control(name)/'CONTROL.json')
def fitfolder(name,fold):return control(name)/'expert_fitting'/f'K{spec(name)["K"]}'/f'fold{fold}'
def dose_label(dose):return {1.:'L1',1.5:'L15',2.:'L2'}[float(dose)]
def location(name,screen=False):
    s=spec(name);return control(name)/f'library/K{s["K"]}'/('screen' if screen else dose_label(s['dose']))


def prepare(a):
    check_code();grid=read(GRID);assert grid['status']=='PASS_B13_USER_IL_V1_FINAL_GRID'
    best=grid['best_observation'];assert abs(test_value(best)-grid['best_TEST'])<1e-10
    if grid['best_TEST']<=92.:
        atomic(BASE/'CONDITIONAL_CLOSEOUT.json',dict(status='PASS_B13_IL_V1_E2E_ABLATIONS_NOT_TRIGGERED',
            time=stamp(),source=ref(GRID),best_TEST=grid['best_TEST'],threshold='strictly above92',
            large_K_already_explored_unconditionally=True),True)
        return
    eligible=[m for m in grid['models'] if test_value(m)>92. and test_value(best)-test_value(m)<=.05]
    chosen=min(eligible,key=lambda m:(m['K'],-test_value(m),m['dose']))
    cfg=read(chosen['config']['path']);K=cfg['K'];dose=cfg['lambda_fixed']
    source_root=ROOT/'stage4_il_v1_clean' if K==8 else ROOT/'stage8_multi_experts/IL_v1/run_v1'
    native_fit=source_root/'expert_fitting' if K==8 else source_root/f'expert_fitting/K{K}'
    manifest=source_root/'library_batched_v1/CASES.json' if K==8 else source_root/'library/CASES.json'
    pair=read(source_root/'expert_fitting/PAIRS.json');assert pair['all_from_original_IL'] and pair['all_qualified_actual_v1_PDMS']
    source_bank=Path(cfg['source_experts']['path']) if K==8 else source_root/f'library/K{K}/{"L1" if dose==1 else "L15"}/BANK_SELECTION.json'
    selected=read(source_bank);assert selected['K']==K and not selected['uses_TUNE_or_TEST']
    native={str(f):ref(native_fit/f'fold{f}/COMPLETE.json') for f in [-1,0,1,2,3,4]}
    variants=[]
    for seed in [2026111401,2026111402,2026111403]:variants.append(dict(name=f'RANDOM384_S{seed}',kind='random384',rank=384,library_seed=seed,priority=1))
    for kind in ['shuffled_pairs','random_groups']:
        for seed in [2026111301,2026111302,2026111303]:variants.append(dict(name=f'{kind.upper()}_S{seed}',kind=kind,rank=48,library_seed=seed,priority=2 if kind=='shuffled_pairs' else 3))
    variants += [dict(name='LIGHT_DIRECT',kind='light_direct',rank=48,library_seed=0,priority=4),
        dict(name='FIXED_NATIVE_CENTERS',kind='fixed_native',rank=48,library_seed=0,priority=4),
        dict(name='D64_NATIVE_GROUPS',kind='space',rank=64,library_seed=0,priority=5),
        dict(name='FULL384_NATIVE_GROUPS',kind='space',rank=384,library_seed=0,priority=6)]
    for seed in [2026111301,2026111302,2026111303]:variants.append(dict(name=f'RANDOM_D48_S{seed}',kind='random48',rank=48,library_seed=seed,priority=7))
    protocol=dict(status='FROZEN_B13_IL_V1_OWN_CORE_E2E_CONTROLS',time=stamp(),source_grid=ref(GRID),
        highest_observation=best,selected=chosen,selected_config=chosen['config'],K=K,dose=dose,
        selection_uses_TEST=True,near_tie_rule='Within0.05 of best and above92; prefer fewer experts',
        competitor_threshold_strictly_above_92=True,
        selected_can_compete_with_RL_formal_core=test_value(chosen)>92.4073918466,
        RL_formal_three_seed_reference=92.4073918466,
        historical_RL_main_not_overwritten=True,
        exact_native_folds=native,source_pairing=ref(source_root/'expert_fitting/PAIRS.json'),
        source_cases=ref(manifest),source_operator_selection=ref(source_bank),
        baseline_is_actual_declared_IL_workflow=True,uses_new_E1_baseline=False,
        reuses_only_identical_feedback_or_weights=True,variants=variants,
        operator_methods=['centroid_D0','mlp'],MLP_updates=2000,training_seeds=[20261026,20261027,20261028],
        each_control_requires_own_full_feedback_and_fresh_A_and_FH=True,
        no_Oracle_only_controls=True,near_expiry_take_highest_value_E2E_controls_first=True,
        accepted_feedback_kernel=ref(ROOT/'stage4_il_v1_clean/engineering_batch_feedback_v1/code/b13_mixed_library.py'))
    atomic(BASE/'PROTOCOL.json',protocol,True)
    cases=read(manifest)
    for item in variants:
        root=control(item['name']);c=dict(item,status='FROZEN_B13_IL_OWN_CORE_CONTROL',K=K,dose=dose,native_folds=native,
            source_pairing=protocol['source_pairing'],source_operator_selection=protocol['source_operator_selection'])
        atomic(root/'CONTROL.json',c,True)
        atomic(root/'expert_fitting/PAIRS.json',dict(pair,source_exact_pairing=protocol['source_pairing']),True)
        for rel,source in [('DATA.json',source_root/'DATA.json'),
            ('input_cache/COMPLETE.json',Path(cfg['driver_conditions'])),
            ('base/COMPLETE.json',ROOT/'stage4_il_v1_clean/base/COMPLETE.json'),
            ('base/behavior/COMPLETE.json',ROOT/'stage4_il_v1_clean/base/behavior/COMPLETE.json')]:
            atomic(root/rel,dict(read(source),source_reused=ref(source)),True)
        atomic(root/'CASES.json',dict(cases,K_menu=[K],strength_menu=[dose],source_exact_cases=ref(manifest)),True)
        atomic(root/'MULTI_SPEC.json',dict(branch='IL_v1',methods=['centroid_D0','mlp'],K_menu=[K],doses=[dose],
            source_pairing=protocol['source_pairing'],own_actual_main_baseline=True),True)
        for screen in [True,False]:
            folder=location(item['name'],screen);folder.mkdir(parents=True,exist_ok=True)
            (folder/'CASES.json').symlink_to(root/'CASES.json')
    print('IL_V1_OWN_CORE_CONDITIONAL_CONTROLS_FROZEN',K,dose,len(variants),flush=True)


def native_payload(name,fold):
    source=spec(name)['native_folds'][str(fold)];assert sha(source['path'])==source['sha256']
    proof=read(source['path']);assert sha(proof['artifact']['path'])==proof['artifact']['sha256']
    return pickle.loads(Path(proof['artifact']['path']).read_bytes())


def fit(a):
    environment('IL_v1_conditional_fit/'+a.control+'/'+str(a.fold),'v2');check_code()
    import numpy as np,torch
    from b13_expert_fit import modules
    from b13_frontend_fit import shuffled_assignment
    torch.set_num_threads(1);geo,ops=modules();s=spec(a.control);native=native_payload(a.control,a.fold)
    pairs=read(control(a.control)/'expert_fitting/PAIRS.json');arrays=np.load(pairs['artifact']['path'])
    take=native['fit_indices'];held=native['held_indices'];rows=pairs['rows'];F=arrays['base'][take];S=arrays['teacher'][take]
    K=s['K'];D0=float(native['D0']);rng=np.random.default_rng(s['library_seed']+100*(a.fold+1));kind=s['kind']
    B=native['basis'].copy();cluster=copy.deepcopy(native['cluster']);labels=cluster['labels'].copy();permutation=np.arange(len(take))
    if kind in ['random384','random48','fixed_native']:
        assert a.fold==-1,'Fixed banks need no fitted operator OOF selection'
        if kind=='fixed_native':
            slots=read(s['source_operator_selection']['path'])['slots'][1:]
            physical=np.stack([(2*native['experts'][(j-1)%K]['centroid_D0'])@B.T for j in slots])
            for v in physical:v*=min(1.,2*D0/max(float(np.linalg.norm(v)/np.sqrt(384.)),1e-20))
        else:
            width=384 if kind=='random384' else 48
            # Directions are independent of paired coordinates, original angles and conditional amplitudes.
            unit=np.random.default_rng(s['library_seed']).normal(size=(K,width));unit/=np.linalg.norm(unit,axis=1,keepdims=True)
            physical=unit if kind=='random384' else unit@B.T
            physical*=2*D0*np.sqrt(384.)
        norms=np.sqrt(np.square(physical).mean(-1));assert np.max(abs(norms-2*D0))<1e-8
        payload=dict(fixed_physical_vectors=physical,physical_before_lambda_RMS=2*D0,
            dose=s['dose'],D0=D0,kind=kind,independent_random_directions=kind!='fixed_native')
    else:
        if kind=='shuffled_pairs':
            permutation=shuffled_assignment([rows[i]['session'] for i in take],rng);S=S[permutation]
            d=S-F;rms=np.sqrt(np.square(d).mean(1));space=geo.fit_space(F,S,rms,'D','valid_shared384',48)
            assert space['status']=='VALID_SPACE';B=space['basis'];geo.K_MENU=tuple(range(1,33))
            geometry=geo.geometry(B,dict(view='valid_shared384'),np.full(len(take),.5),d,rms)
            identity=hashlib.sha256((pairs['artifact']['sha256']+'|'+str(a.fold)).encode()).hexdigest()
            cluster=geo.cluster(geometry,'C_to_P',K,[rows[i]['token'] for i in take],[rows[i]['session'] for i in take],identity)
            assert cluster['status']=='VALID_DIRECTION_CLUSTER';labels=cluster['labels'].copy()
        elif kind=='random_groups':
            counts=np.bincount(labels,minlength=K);labels=np.repeat(np.arange(K),counts);rng.shuffle(labels)
            assert np.array_equal(np.bincount(labels,minlength=K),counts)
            unit=S-F;unit/=np.maximum(np.linalg.norm(unit,axis=1,keepdims=True),1e-12)
            centers=np.stack([unit[labels==k].mean(0) for k in range(K)]);centers/=np.maximum(np.linalg.norm(centers,axis=1,keepdims=True),1e-12)
            cluster.update(labels=labels,centers=centers)
        else:
            assert kind=='space'
            if s['rank']==64:
                rms=np.sqrt(np.square(S-F).mean(1));space=geo.fit_space(F,S,rms,'D','valid_shared384',64)
                assert space['status']=='VALID_SPACE' and np.max(abs(space['basis'][:,:48]-B))<1e-10;B=space['basis']
            else:assert s['rank']==384;B=np.eye(384);space=dict(status='FULL384_IDENTITY_NO_PROJECTION',basis=B,center=np.zeros(384),rank=384)
            assert np.array_equal(labels,native['cluster']['labels'])
        experts=[]
        for k in range(K):
            ix=np.flatnonzero(labels==k);f=F[ix]@B;t=S[ix]@B;d=t-f
            unit=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12);center=unit.mean(0)
            centroid=center/max(float(np.linalg.norm(center)),1e-12)*D0*np.sqrt(384.)
            training=ops.MLPTrainingSession(ops.paired_rows(f,t),D0,20261113+k,'cpu');curve=[]
            for step in range(2000):
                value=training.step()
                if step%200==0:curve.append({key:v for key,v in value.items() if key!='batch_indices'})
            experts.append(dict(cluster=k,centroid_D0=centroid,MLP=training.snapshot(),
                fit_source_indices=take[ix],teacher_source_indices=take[permutation[ix]],curve=curve))
        payload=dict(basis=B,cluster=cluster,D0=D0,experts=experts,fit_indices=take,held_indices=held,
            folds=native['folds'],pairing_permutation=permutation,kind=kind,rank=B.shape[1])
    out=fitfolder(a.control,a.fold);out.mkdir(parents=True,exist_ok=True);p=out/'PROPOSALS.pkl'
    with p.open('xb') as f:pickle.dump(payload,f,protocol=pickle.HIGHEST_PROTOCOL)
    atomic(out/'COMPLETE.json',dict(status='FITTED_B13_IL_OWN_CORE_CONTROL',time=stamp(),
        control=a.control,K=K,rank=s['rank'],fold=a.fold,artifact=ref(p),
        actual_native_fold=spec(a.control)['native_folds'][str(a.fold)],all_TUNE_TEST_excluded=True),True)


class Bank:
    def __init__(self,name,fold):
        from b13_expert_fit import modules
        _,self.ops=modules();self.spec=spec(name);d=read(fitfolder(name,fold)/'COMPLETE.json')
        self.payload=pickle.loads(Path(d['artifact']['path']).read_bytes());self.models=[]
        if 'fixed_physical_vectors' in self.payload:return
        for e in self.payload['experts']:
            saved=e['MLP'];m=self.ops.old.make_mlp(self.payload['basis'].shape[1],saved['seed'],'cpu')
            m.load_state_dict(saved['model']);m.eval().requires_grad_(False);self.models.append(m)

    def shifts(self,mean,dose=1.5):
        import numpy as np,torch
        p=self.payload;D0=p['D0'];values=[np.zeros(384,np.float32)]
        if 'fixed_physical_vectors' in p:
            values.extend((dose*p['fixed_physical_vectors']).astype(np.float32));return np.stack(values)
        B=p['basis'];x=mean.astype(np.float64)@B
        for method in ['centroid_D0','mlp']:
            for j,e in enumerate(p['experts']):
                if method=='centroid_D0':q=e['centroid_D0'].copy()
                else:
                    saved=e['MLP'];v=torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
                    with torch.no_grad():q=self.models[j](v)[0].numpy().astype(np.float64)*saved['D0']
                delta=(2*q)@B.T;delta*=min(1.,2*D0/max(float(np.linalg.norm(delta)/np.sqrt(384.)),1e-20))
                values.append((dose*delta).astype(np.float32))
        return np.stack(values)


def bind(a):
    """Reuse the accepted batched-G kernel; bind all writes to this control."""
    import importlib.util
    source=ROOT/'stage4_il_v1_clean/engineering_batch_feedback_v1/code/b13_mixed_library.py'
    assert read(BASE/'PROTOCOL.json')['accepted_feedback_kernel']==ref(source)
    loader=importlib.util.spec_from_file_location('b13_conditional_mixed_kernel',source)
    kernel=importlib.util.module_from_spec(loader);loader.loader.exec_module(kernel)
    s=spec(a.control);a.K=s['K'];a.dose=s['dose']
    screen=a.scope.endswith('OOF') or a.action=='select'
    kernel.BASE=control(a.control);kernel.LIB=location(a.control,screen);kernel.K=s['K']
    kernel.DOSE=1.5 if screen else s['dose'];kernel.FIT_ROOT=kernel.BASE/'expert_fitting'
    kernel.fitfolder=lambda fold:fitfolder(a.control,fold)
    from b13_il_library import head
    kernel.head=head
    class BoundBank(Bank):
        def __init__(self,fold):super().__init__(a.control,fold)
    kernel.Bank=BoundBank
    old_environment=kernel.environment
    kernel.environment=lambda label,*args,**kwargs:old_environment('conditional_IL/'+a.control+'/'+label,*args,**kwargs)
    # The large-K selector imports this name internally; it must read the same bound chunks.
    sys.modules['b13_mixed_library']=kernel
    return kernel


def feedback(a):
    kernel=bind(a)
    if a.action!='select' or spec(a.control)['K']==8:return getattr(kernel,a.action)(a)
    import b13_multiexpert as large
    import b13_il_library as il
    large.RUN=control(a.control);il.canonical_permutation=lambda K,fold:kernel.permutation(fold)
    return large.select(a)


def pool(a):
    check_code();s=spec(a.control);devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    screen=a.scope.endswith('OOF');out=location(a.control,screen)/a.scope/f'pools/{a.pool:02d}'
    out.mkdir(parents=True,exist_ok=True);children=[]
    for j in range(64):
        rank=a.pool*64+j;log=(out/f'rank{rank:04d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--control',a.control,
            '--scope',a.scope,'--rank',str(rank),'--world',str(a.world)]
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT),log,rank))
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,returncode=rc))
    assert not errors,errors
    atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL',time=stamp(),
        control=a.control,K=s['K'],dose=s['dose'],scope=a.scope,pool=a.pool),True)


def fit_pack(a):
    check_code();s=spec(a.control)
    folds=[-1] if s['kind'] in ['random384','random48','fixed_native'] else [-1,0,1,2,3,4]
    out=control(a.control)/'expert_fitting/launch';out.mkdir(parents=True,exist_ok=True);children=[]
    for fold in folds:
        log=(out/f'fold{fold}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit','--control',a.control,'--fold',str(fold)]
        children.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT),log,fold))
    errors=[]
    for child,log,fold in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(fold=fold,returncode=rc))
    assert not errors,errors
    atomic(control(a.control)/'expert_fitting/COMPLETE.json',dict(status='FITTED_B13_IL_CONDITIONAL_CONTROL_FOLDS',
        time=stamp(),control=a.control,folds=folds,source_actual_IL_baseline=True),True)


def publish(a):
    check_code();s=spec(a.control);out=location(a.control)
    if s['kind'] in ['random384','random48','fixed_native']:
        d=dict(status='FROZEN_B13_MIXED_NEW_BASE_OPERATOR_BANK',time=stamp(),K=s['K'],slots=list(range(s['K']+1)),
            families=[s['kind']]*s['K'],uses_TUNE_or_TEST=False,no_operator_search_for_fixed_directions=True,
            conditional_vs_fixed_operator_difference_explicit=True)
    else:
        source=location(a.control,True)/'BANK_SELECTION.json';d=dict(read(source),source_OOF=ref(source))
    atomic(out/'BANK_SELECTION.json',dict(d,execution_dose=s['dose'],screening_dose=1.5),True)
    atomic(out/'BANK_READY.json',dict(status='FROZEN_B13_IL_CONDITIONAL_CONTROL_BANK',time=stamp(),control=a.control,
        source=ref(out/'BANK_SELECTION.json')),True)


def config_path(name,seed):return control(name)/f'configs/S{seed}.json'


def configurations(a):
    check_code();s=spec(a.control);p=read(BASE/'PROTOCOL.json');source=read(p['selected_config']['path'])
    proof=Path(source['behavior_teacher']) if s['kind']=='light_direct' else location(a.control)/'merged/COMPLETE.json';done=read(proof)
    assert done['K']==s['K'] and done['lambda_fixed']==s['dose'] and done['scenes']==115434
    paths=[]
    for seed in [20261026,20261027,20261028]:
        cfg=dict(source,name=f'IL_COND_{a.control}_K{s["K"]}_S{seed}',K=s['K'],seed=seed,
            course='DIRECT3',base_family='IL_V1',workflow_root=str(control(a.control)/'workflow'),
            data_manifest=str(control(a.control)/'DATA.json'),driver_conditions=str(control(a.control)/'input_cache/COMPLETE.json'),
            native_head_source=source.get('native_head_source',str(ROOT/'stage4_v2/behavior_teacher/COMPLETE.json')),
            delta_path=done['delta_path'],trajectory_path=done['trajectory_path'],components_path=done['components_path'],
            behavior_teacher=str(proof),source_experts=source['source_experts'] if s['kind']=='light_direct' else ref(location(a.control)/'BANK_SELECTION.json'),
            conditional_core_baseline=p['selected_config'],own_control_spec=ref(control(a.control)/'CONTROL.json'))
        if s['kind']=='light_direct':
            cfg.update(auxiliary_kind='TOKEN_READOUT',course='LIGHT_READOUT',learning_rate=1e-4,
                light_blocks=2,light_width=256,light_queries=8,light_initialization='fresh random seed',
                light_native_DiT_calls=0,comparison='whole readout design; native-prior, architecture and learning-rate differences declared')
        cfg.pop('source_protocol',None)
        path=config_path(a.control,seed);atomic(path,cfg,True);paths.append(str(path))
    atomic(control(a.control)/'CONFIGS_READY.json',dict(status='READY_B13_IL_CONDITIONAL_FRESH_CONFIGS',time=stamp(),
        configs=paths,fresh_initialization_same_budget_as_actual_core=True),True)


def auxiliary_smoke(a):
    if spec(a.control)['kind']=='light_direct':
        check_code();environment('IL_v1_light_direct_DSW')
        import torch
        from b13_v1_core import Data,make_model
        cfg=read(config_path(a.control,a.seed));torch.manual_seed(cfg['seed']);torch.set_num_threads(1)
        data=Data(cfg);model=make_model(cfg).cuda();e={k:v.cuda() for k,v in data.batch(data.ids[:2]).items()}
        out=model(e);assert out['trajectory'].shape==(2,cfg['K']+1,8,3) and model.calls==0
        loss=16*(out['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        assert gradient>0 and torch.isfinite(loss)
        atomic(Path(cfg['workflow_root'])/f'engineering/K{cfg["K"]}/DSW_GATE.json',
            dict(status='PASS_B13_IL_CONDITIONAL_LIGHT_A_DSW',time=stamp(),loss=float(loss),gradient=float(gradient),
                shape=list(out['trajectory'].shape),native_DiT_calls=0,source_actual_core=read(BASE/'PROTOCOL.json')['selected_config']),True)
        return
    from b13_user_scope_execution import batch_teacher_smoke
    a.config=str(config_path(a.control,a.seed));batch_teacher_smoke(a)


def auxiliary_gate(a):
    check_code();cfg=read(config_path(a.control,a.seed));wf=Path(cfg['workflow_root'])
    run=wf/'runs'/cfg['name']/'real16';assert read(run/'COMPLETE.json')['engineering_only'];checks=[]
    for e in range(1,5):
        folder=run/f'epoch{e}';done=read(folder/'COMPLETE.json')
        ranks=[read(folder/f'rank{j:02d}_FINAL.json') for j in range(16)]
        exposure=[read(folder/f'rank{j:02d}_EXPOSURE.json') for j in range(16)]
        expected_calls=0 if spec(a.control)['kind']=='light_direct' else 3
        assert done['engineering_only'] and done['calls']==expected_calls and any(t['gradient']>0 for t in done['trace'])
        assert len({r['weights_sha256'] for r in ranks})==1
        assert len({i for r in exposure for i in r['indices']})==32
        checks.append(dict(epoch=e,rank_count=16,calls=expected_calls,distinct_first_batch=32))
    atomic(wf/f'engineering/K{cfg["K"]}/REAL16_GATE.json',dict(status='PASS_B13_IL_CONDITIONAL_A_REAL16',
        time=stamp(),control=a.control,checks=checks),True)


def run_model(a):
    """Delegate the unchanged formal A/prediction/FH kernels with explicit config."""
    check_code();path=str(config_path(a.control,a.seed));code=Path(__file__).parent
    if a.operation=='A':
        args=['launch','--config',path]
        if a.phase=='real16':args+=['--scope','real16','--steps','2']
        script='b13_v1_launch.py'
    elif a.operation=='prediction':script='b13_v1_prediction.py';args=['pool','--config',path]
    else:assert a.operation=='score';script='b13_v1_score.py';args=['--config',path]
    result=subprocess.run([sys.executable,'-u','-B',str(code/script),*args],cwd=W,env=os.environ.copy())
    assert result.returncode==0,(script,a.control,a.seed,result.returncode)


def score_pack(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');seeds=[int(s) for s in a.seeds.split(',')]
    assert len(seeds)<=len(devices);folder=control(a.control)/'workflow/score_pack';folder.mkdir(parents=True,exist_ok=True)
    children=[]
    for j,seed in enumerate(seeds):
        log=(folder/f'S{seed}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'run_model','--control',a.control,'--operation','score','--seed',str(seed)]
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT),log,seed))
    errors=[]
    for child,log,seed in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(seed=seed,returncode=rc))
    assert not errors,errors
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_CONDITIONAL_FH_PACK',time=stamp(),
        control=a.control,seeds=seeds,one_training_process_per_GPU=True),True)


def check_model(name,seed):
    import b13_il_v1_clean_workflow as implementation
    root=control(name);implementation.BASE=root;implementation.WF=root/'workflow'
    implementation.config_path=lambda K,dose,s:config_path(name,s)
    return implementation.check_model(read(config_path(name,seed)))


def native_config_path(seed):
    chosen=read(BASE/'PROTOCOL.json')['selected_config']
    assert sha(chosen['path'])==chosen['sha256']
    path=Path(chosen['path']);original=read(path)
    assert path.name.count('S'+str(original['seed']))==1
    return path.with_name(path.name.replace('S'+str(original['seed']),'S'+str(seed)))


def native_check(seed):
    import b13_il_v1_clean_workflow as implementation
    cfg=read(native_config_path(seed));assert cfg['base_family']=='IL_V1'
    implementation.BASE=Path(cfg['data_manifest']).parent
    implementation.WF=Path(cfg['workflow_root'])
    implementation.config_path=lambda K,dose,s:native_config_path(s)
    return implementation.check_model(cfg)


def baseline_dispatch(a):
    """Fill only genuinely missing seeds of the actual selected native recipe."""
    check_code();protocol=read(BASE/'PROTOCOL.json');assert read(GRID)['best_TEST']>92.
    code=Path(__file__).parent;tasks=[];score_seeds=[];predictions=[]
    for seed in protocol['training_seeds']:
        cfgpath=native_config_path(seed);cfg=read(cfgpath);wf=Path(cfg['workflow_root']);name=cfg['name']
        expected=read(protocol['selected_config']['path'])
        assert {k:v for k,v in cfg.items() if k not in ['name','seed']}=={k:v for k,v in expected.items() if k not in ['name','seed']}
        run=wf/'runs'/name/'formal/COMPLETE.json';pred=wf/'predictions'/name/'formal/COMPLETE.json'
        score=wf/'scorers'/name/'formal/COMPLETE.json';key=f'b13_cond_actual_native_S{seed}'
        if not run.exists():
            gate=wf/f'engineering/K{cfg["K"]}/REAL16_GATE.json';status=read(gate)['status'];assert status.startswith('PASS_B13_')
            tasks.append(submit(key+'_A',code/'b13_v1_launch.py',['launch','--config',cfgpath],gpu=16,cpu=80,
                needs=[need(gate,status)],priority=170))
        if not pred.exists():
            tasks.append(submit(key+'_prediction',code/'b13_v1_prediction.py',['pool','--config',cfgpath],gpu=16,cpu=80,
                needs=[need(run,'COMPLETE_B13_CORE_COURSE')],priority=171))
        if not score.exists():
            score_seeds.append(seed);predictions.append(need(pred,'COMPLETE_B13_V1_PREDICTIONS'))
    if score_seeds:
        atomic(BASE/'BASELINE_SCORE_CONFIGS.json',dict(seeds=score_seeds,time=stamp()),True)
        tasks.append(submit('b13_cond_actual_native_FH',Path(__file__).resolve(),['baseline_score_pack'],
            gpu=len(score_seeds),cpu=32,needs=predictions,priority=172))
    needs=[]
    for seed in protocol['training_seeds']:
        cfg=read(native_config_path(seed));needs.append(need(Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal/COMPLETE.json','COMPLETE_B13_V1_CORE_SCORER'))
    tasks.append(submit('b13_cond_actual_native_acceptance',Path(__file__).resolve(),['baseline_accept'],cpu=24,needs=needs,priority=170))
    atomic(ROOT/'resources/submissions/conditional_actual_native_baseline.json',dict(time=stamp(),tasks=tasks,
        source_actual_selected_native=protocol['selected_config'],no_new_bank_or_recipe=True),True)


def baseline_score_pack(a):
    check_code();seeds=read(BASE/'BASELINE_SCORE_CONFIGS.json')['seeds'];devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(devices)>=len(seeds);folder=BASE/'baseline_score_pack';folder.mkdir(parents=True,exist_ok=True);children=[]
    for j,seed in enumerate(seeds):
        log=(folder/f'S{seed}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',str(native_config_path(seed))]
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT),log,seed))
    errors=[]
    for child,log,seed in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(seed=seed,returncode=rc))
    assert not errors,errors
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_CONDITIONAL_ACTUAL_BASELINE_FH',time=stamp(),seeds=seeds),True)


def baseline_accept(a):
    check_code();import numpy as np
    protocol=read(BASE/'PROTOCOL.json');models=[native_check(s) for s in protocol['training_seeds']];statistics={}
    for pop in ['TRAIN','TUNE','TEST']:
        rows=[next(r for r in m['rows'] if r['main'] and r['population']==pop) for m in models]
        values=np.array([r['PDMS'] for r in rows]);statistics[pop]=dict(mean=float(values.mean()),
            training_seed_SD=float(values.std(ddof=1)),values=values.tolist(),Base=rows[0]['Base_PDMS'],
            delta=float(values.mean()-rows[0]['Base_PDMS']),Oracle=rows[0]['Oracle_PDMS'])
    atomic(BASE/'ACTUAL_NATIVE_BASELINE.json',dict(status='PASS_B13_IL_OWN_CORE_THREE_SEED_BASELINE',time=stamp(),
        selected_actual_native=protocol['selected_config'],models=models,statistics=statistics,
        no_E1_or_alternative_bank=True),True)


def fixed_identity(a):
    """If the main bank is already all fixed, R6 is the identical experiment."""
    check_code();import numpy as np
    p=read(BASE/'PROTOCOL.json');s=spec(a.control);assert s['kind']=='fixed_native'
    bank=read(p['source_operator_selection']['path']);assert set(bank['families'])=={'centroid_D0'}
    cfg=read(p['selected_config']['path']);deltas=np.load(cfg['delta_path'],mmap_mode='r')
    assert deltas.shape==(115434,s['K']+1,384)
    fixed=np.array(deltas[0]);assert np.array_equal(fixed[0],np.zeros(384,np.float32))
    for start in range(0,len(deltas),1024):
        assert np.array_equal(np.asarray(deltas[start:start+1024]),np.broadcast_to(fixed,(min(1024,len(deltas)-start),*fixed.shape)))
    native=native_payload(a.control,-1);physical=[]
    for slot in bank['slots'][1:]:
        vector=(2*native['experts'][(slot-1)%s['K']]['centroid_D0'])@native['basis'].T
        vector*=min(1.,2*native['D0']/max(float(np.linalg.norm(vector)/np.sqrt(384.)),1e-20))
        physical.append((s['dose']*vector).astype(np.float32))
    error=float(np.max(abs(np.stack(physical)-fixed[1:])))
    assert error<2e-7,error
    baseline=read(BASE/'ACTUAL_NATIVE_BASELINE.json')
    atomic(control(a.control)/'ACCEPTANCE.json',dict(status='PASS_B13_IL_OWN_CORE_IDENTICAL_FIXED_CONTROL_REUSE',time=stamp(),
        control=ref(control(a.control)/'CONTROL.json'),models=baseline['models'],statistics=baseline['statistics'],
        actual_IL_core_baseline=p['selected_config'],no_new_E1_baseline=True,
        all_candidate_delta_rows_bitwise_constant=True,centroid_reconstruction_maximum_error=error,
        control_defined_as_exact_original_fixed_bank=True,identical_native_baseline=ref(BASE/'ACTUAL_NATIVE_BASELINE.json'),
        reused_identical_feedback_and_models=True,no_new_training_or_feedback=True,
        cannot_measure_conditional_operator_value_when_main_already_fixed=True),True)


def comparative_accept(a):
    """Compare frozen controls with the same recipe's three seeds, not a lone best."""
    check_code();import numpy as np
    baseline=read(BASE/'ACTUAL_NATIVE_BASELINE.json');names=a.libraries.split(',');records=[]
    for name in names:
        source=control(name)/'ACCEPTANCE.json';item=read(source);rows=[]
        assert sorted(m['seed'] for m in item['models'])==sorted(m['seed'] for m in baseline['models']), 'Final comparison requires the same declared training-seed coverage'
        for population in ['TRAIN','TUNE','TEST']:
            def vectors(models):
                result=[];indices=None
                for model in models:
                    receipt=next(r['source'] for r in model['rows'] if r['main'] and r['population']==population)
                    assert sha(receipt['path'])==receipt['sha256'];payload=np.load(read(receipt['path'])['result']['path'])
                    if indices is None:indices=payload['indices'].copy()
                    assert np.array_equal(indices,payload['indices']);result.append(payload['selected_per_noise'].mean(1))
                return indices,np.mean(result,axis=0)
            ix,ordinary=vectors(item['models']);bx,native=vectors(baseline['models']);assert np.array_equal(ix,bx)
            meta=read(read(BASE/'PROTOCOL.json')['selected_config']['path'])
            data=read(meta['data_manifest']);sessions=np.array([data['rows'][int(i)]['session'] for i in ix])
            unique=np.unique(sessions);delta=ordinary-native
            sums=np.array([delta[sessions==s].sum() for s in unique]);counts=np.array([(sessions==s).sum() for s in unique])
            rng=np.random.default_rng(2026111501);draws=[]
            for _ in range(4000):
                sample=rng.integers(0,len(unique),len(unique));draws.append(float(sums[sample].sum()/counts[sample].sum()))
            rows.append(dict(population=population,ordinary_PDMS=float(ordinary.mean()),native_PDMS=float(native.mean()),
                delta_vs_actual_native=float(delta.mean()),session_count=len(unique),session_paired_interval95=np.quantile(draws,[.025,.975]).tolist(),
                Base_PDMS=item['statistics'][population]['Base'],Oracle_PDMS=item['statistics'][population]['Oracle']))
        records.append(dict(name=name,source=ref(source),comparisons=rows))
    tag=hashlib.sha256('|'.join(names).encode()).hexdigest()[:12]
    atomic(BASE/f'comparisons/{tag}.json',dict(status='PASS_B13_IL_ACTUAL_CORE_PAIRED_E2E_COMPARISON',time=stamp(),
        native=ref(BASE/'ACTUAL_NATIVE_BASELINE.json'),controls=records,confidence_scope='paired sessions; training-seed dispersion separately reported',
        session_bootstrap_resamples=4000,training_seed_coverage_matched=True,
        fixed_random_vs_conditional_operator_difference_explicit=True),True)


def accept(a):
    check_code();import numpy as np
    seeds=read(control(a.control)/'workflow/score_pack/COMPLETE.json')['seeds'];models=[check_model(a.control,s) for s in seeds]
    statistics={}
    for population in ['TRAIN','TUNE','TEST']:
        rows=[next(r for r in m['rows'] if r['main'] and r['population']==population) for m in models]
        values=np.array([r['PDMS'] for r in rows]);base=rows[0]['Base_PDMS']
        statistics[population]=dict(mean=float(values.mean()),training_seed_SD=float(values.std(ddof=1)) if len(values)>1 else None,
            values=values.tolist(),Base=base,delta=float(values.mean()-base),Oracle=rows[0]['Oracle_PDMS'])
        native=read(BASE/'PROTOCOL.json')['selected']
        native_row=next(r for r in native['rows'] if r['main'] and r['population']==population)
        statistics[population].update(selected_actual_native_model_PDMS=native_row['PDMS'],
            delta_vs_actual_native_model=float(values.mean()-native_row['PDMS']),
            native_reference_seed=native['seed'],single_native_vs_control_seed_mean=len(models)>1)
    atomic(control(a.control)/'ACCEPTANCE.json',dict(status='PASS_B13_IL_OWN_CORE_FRESH_E2E_CONTROL',time=stamp(),
        control=ref(control(a.control)/'CONTROL.json'),models=models,statistics=statistics,
        actual_IL_core_baseline=read(BASE/'PROTOCOL.json')['selected_config'],
        no_new_E1_baseline=True,own_full_feedback_and_fresh_A_FH_verified=True,
        actual_complete_TRAIN_TUNE_TEST=True),True)
    print('IL_OWN_CORE_CONTROL_ACCEPTED',a.control,statistics['TEST'],flush=True)


def dispatch(a):
    """Submit only named, already-frozen controls after the actual IL main gate."""
    check_code();protocol=read(BASE/'PROTOCOL.json')
    assert protocol['selected']['K'] in [8,16,32] and protocol['source_grid']==ref(GRID)
    assert read(GRID)['best_TEST']>92.
    remaining_cost=ROOT/'stage8_multi_experts/IL_v1/deployment_highest_v3/ACCEPTANCE.json'
    assert read(remaining_cost)['status']=='PASS_B13_HIGHEST_MULTIK_RAW_COST','Finish highest-only multiexpert costs before conditional E2E controls'
    names=a.libraries.split(',') if a.libraries else [a.control]
    assert names and all(names)
    seeds=[int(v) for v in a.seeds.split(',')];assert set(seeds)<=set([20261026,20261027,20261028])
    code=Path(__file__).parent;p=code/Path(__file__).name;tasks=[]
    for name in names:
        s=spec(name);K=s['K'];base=170+10*s['priority'];key='b13_cond_'+name
        def add(suffix,action,args=(),gpu=0,cpu=16,needs=(),offset=0):
            ident=key+'_'+suffix
            tasks.append(submit(ident,p,[action,'--control',name,*args],gpu=gpu,cpu=cpu,needs=needs,priority=base+offset))
        root=control(name);screen=location(name,True);full=location(name)
        native_bank=read(protocol['source_operator_selection']['path'])
        if s['kind']=='fixed_native' and set(native_bank['families'])=={'centroid_D0'}:
            add('identity_reuse','fixed_identity',cpu=24,
                needs=[need(BASE/'ACTUAL_NATIVE_BASELINE.json','PASS_B13_IL_OWN_CORE_THREE_SEED_BASELINE')])
            continue
        light=s['kind']=='light_direct'
        if not light:
            add('fit','fit_pack',cpu=40,needs=[need(root/'CONTROL.json','FROZEN_B13_IL_OWN_CORE_CONTROL')])
        fits=need(root/'expert_fitting/COMPLETE.json','FITTED_B13_IL_CONDITIONAL_CONTROL_FOLDS')
        if s['kind'] in ['random384','random48','fixed_native']:
            add('publish','publish',cpu=8,needs=[fits])
        elif not light:
            add('OOF_DSW','worker',['--scope','DSW_OOF','--world','1'],gpu=1,cpu=8,needs=[fits],offset=1)
            add('OOF_DSW_gate','gate',['--scope','DSW_OOF'],cpu=8,
                needs=[need(screen/'DSW_OOF/workers/000/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_RANK')])
            add('OOF_real16','pool',['--scope','real16OOF','--world','64'],gpu=16,cpu=112,
                needs=[need(screen/'DSW_OOF_GATE.json','PASS_B13_MIXED_LIBRARY_DSW')],offset=2)
            add('OOF_real16_gate','gate',['--scope','real16OOF'],cpu=12,
                needs=[need(screen/'real16OOF/pools/00/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL')])
            for q in range(8):add('OOF'+str(q),'pool',['--scope','OOF','--pool',q,'--world','512'],gpu=16,cpu=112,
                needs=[need(screen/'real16OOF_GATE.json','PASS_B13_MIXED_LIBRARY_REAL16')],offset=3)
            add('select','select',['--world','512'],cpu=32,
                needs=[need(screen/f'OOF/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL') for q in range(8)])
            add('publish','publish',cpu=8,
                needs=[need(screen/'BANK_SELECTION.json','FROZEN_B13_MIXED_NEW_BASE_OPERATOR_BANK')])
        if not light:
            dispatch_full_feedback(add,full)
        sourceproof=Path(read(protocol['selected_config']['path'])['behavior_teacher']) if light else full/'merged/COMPLETE.json'
        add('configs','configurations',cpu=16,
            needs=[need(sourceproof,'COMPLETE_B13_EXPANDED_NEW_BASE_FULL_REPAIR_BEHAVIOR')])
        wf=root/'workflow'
        first=seeds[0];cfgname=f'IL_COND_{name}_K{K}_S{first}'
        add('A_DSW','auxiliary_smoke',['--seed',first],gpu=1,cpu=8,
            needs=[need(root/'CONFIGS_READY.json','READY_B13_IL_CONDITIONAL_FRESH_CONFIGS')],offset=1)
        ready='PASS_B13_IL_CONDITIONAL_LIGHT_A_DSW' if light else 'PASS_B13_IL_V1_FRESH_A_DSW' if K==8 else 'PASS_B13_MULTIK_A_DSW'
        add('A_real16','run_model',['--operation','A','--phase','real16','--seed',first],gpu=16,cpu=80,
            needs=[need(wf/f'engineering/K{K}/DSW_GATE.json',ready)],offset=2)
        add('A_real16_gate','auxiliary_gate',['--seed',first],cpu=12,
            needs=[need(wf/'runs'/cfgname/'real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')])
        predictions=[]
        for seed in seeds:
            model=f'IL_COND_{name}_K{K}_S{seed}'
            add(f'S{seed}_A','run_model',['--operation','A','--seed',seed],gpu=16,cpu=80,
                needs=[need(wf/f'engineering/K{K}/REAL16_GATE.json','PASS_B13_IL_CONDITIONAL_A_REAL16')],offset=1)
            add(f'S{seed}_prediction','run_model',['--operation','prediction','--seed',seed],gpu=16,cpu=80,
                needs=[need(wf/'runs'/model/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],offset=2)
            predictions.append(need(wf/'predictions'/model/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
        add('FH','score_pack',['--seeds',a.seeds],gpu=len(seeds),cpu=32,needs=predictions,offset=3)
        add('accept','accept',cpu=24,
            needs=[need(wf/'score_pack/COMPLETE.json','COMPLETE_B13_IL_CONDITIONAL_FH_PACK')])
    tag=hashlib.sha256('|'.join(names).encode()).hexdigest()[:12]
    atomic(ROOT/f'resources/submissions/conditional_IL_own_core_{tag}.json',dict(time=stamp(),tasks=tasks,
        control_names=names,seeds=seeds,actual_core_protocol=ref(BASE/'PROTOCOL.json'),not_E1=True),True)
    print('IL_CONDITIONAL_NAMED_CONTROLS_QUEUED',names,len(tasks),flush=True)


def dispatch_full_feedback(add,full):
    """Shared queue graph, only for a genuinely changed candidate bank."""
    add('full_DSW','worker',['--scope','DSW','--world','1'],gpu=1,cpu=8,
        needs=[need(full/'BANK_READY.json','FROZEN_B13_IL_CONDITIONAL_CONTROL_BANK')],offset=1)
    add('full_DSW_gate','gate',['--scope','DSW'],cpu=8,
        needs=[need(full/'DSW/workers/000/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_RANK')])
    add('full_real16','pool',['--scope','real16','--world','64'],gpu=16,cpu=112,
        needs=[need(full/'DSW_GATE.json','PASS_B13_MIXED_LIBRARY_DSW')],offset=2)
    add('full_real16_gate','gate',['--scope','real16'],cpu=12,
        needs=[need(full/'real16/pools/00/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL')])
    for q in range(16):add('full'+str(q),'pool',['--scope','full','--pool',q,'--world','1024'],gpu=16,cpu=112,
        needs=[need(full/'real16_GATE.json','PASS_B13_MIXED_LIBRARY_REAL16')],offset=3)
    add('merge','merge',['--world','1024'],cpu=32,
        needs=[need(full/f'full/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL') for q in range(16)])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','fit','fit_pack','worker','gate','select','merge','pool','publish','configurations','auxiliary_smoke','auxiliary_gate','run_model','score_pack','accept','dispatch','baseline_dispatch','baseline_score_pack','baseline_accept','fixed_identity','comparative_accept'])
    p.add_argument('--control');p.add_argument('--fold',type=int,default=-1);p.add_argument('--scope',default='full')
    p.add_argument('--world',type=int,default=64);p.add_argument('--rank',type=int,default=0);p.add_argument('--pool',type=int,default=0)
    p.add_argument('--seed',type=int,default=20261026);p.add_argument('--seeds',default='20261026,20261027,20261028')
    p.add_argument('--operation',choices=['A','prediction','score']);p.add_argument('--phase',default='formal')
    p.add_argument('--libraries')
    a=p.parse_args();feedback(a) if a.action in ['worker','gate','select','merge'] else globals()[a.action](a)
