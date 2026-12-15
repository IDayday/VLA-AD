"""Independent per-cluster K16/K32 study; no combinatorial bank search."""
from b13_common import *
import argparse,pickle,shutil,collections


def spec():return read(RUN/'MULTI_SPEC.json')


def build(a):
    assert a.branch in ['RL_v1','IL_v2','IL_v1']
    branch=a.branch;base=ROOT/'stage8_multi_experts'/branch/'run_v1'
    assert not base.exists();base.mkdir(parents=True)
    original=ROOT/'stage4_v2';v2=branch=='IL_v2';rl=branch=='RL_v1'
    if branch=='IL_v1':
        # Latest user scope explores K8/16/32 directly; 92 gates ablations only.
        clean=read(ROOT/'stage4_il_v1_clean/expert_fitting/PAIRS.json')
        assert clean['all_from_original_IL'] and clean['all_qualified_actual_v1_PDMS']
        assert clean['no_RL_states'] and clean['no_IL_v2_qualified_states']
    pairs_source=ROOT/'stage3_ablations/end_to_end/PAIRS.json' if rl else original/'expert_fitting/v2/PAIRS.json' if v2 else ROOT/'stage4_il_v1_clean/expert_fitting/PAIRS.json'
    pair=read(pairs_source)
    methods=['centroid_D0','mlp'] if rl else ['centroid_D0']
    if branch=='IL_v1':
        # Both families were selected in the formal RL core; no canceled K7/9/10 dependency.
        methods=['centroid_D0','mlp']
    state=dict(status='FROZEN_B13_MULTIK_INDEPENDENT_CLUSTER_PROTOCOL',time=stamp(),branch=branch,K_menu=[16,32],doses=[1.,1.5],methods=methods,source_pairs=ref(pairs_source),input_source=str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json' if rl else original/'input_cache_post/v1/COMPLETE.json'),head_source=str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json' if rl else original/'behavior_teacher/COMPLETE.json'),source_main=str(ROOT/'stage2_strength/MAIN_SELECTION.json' if rl else original/'workflow/MAIN_SELECTION.json'),selection='independent best held-session behavior per cluster; cross-cluster and normal harms separate',no_combinatorial_search=True,no_small_K_matching=True,initial_seed=20261026,repeat_seeds=[20261027,20261028],per_K_dose_by_TUNE=True,report='stage8_multi_expert_capacity.html')
    if rl:state['source_main']=str(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json')
    if branch=='IL_v1':state['source_main']=str(ROOT/'stage4_il_v1_clean/workflow/MAIN_SELECTION.json')
    atomic(base/'MULTI_SPEC.json',state,True)
    atomic(base/'expert_fitting/PAIRS.json',dict(pair,private_multi_source=ref(pairs_source)),True)
    for path,source in [(base/'behavior_teacher/COMPLETE.json',state['head_source']),(base/'input_cache_post/v1/COMPLETE.json',state['input_source']),(base/'input_cache/COMPLETE.json',state['input_source'])]:
        atomic(path,dict(read(source),multi_exact_source=ref(source)),True)
    code=base/'code';code.mkdir()
    source_code=Path(__file__).parent
    for p in source_code.glob('*.py'):
        text=p.read_text()
        if branch=='IL_v1' and p.name=='b13_mixed_library.py':
            # Validated engineering kernel: native five-step G, original five noise streams.
            # The new K16/32 context still passes its own DSW and real16 semantic gates.
            text=(ROOT/'stage4_il_v1_clean/engineering_batch_feedback_v1/code/b13_mixed_library.py').read_text()
        if p.name=='b13_common.py':
            assert text.count("RUN=ROOT/'stage4_v2'")==1
            text=text.replace("RUN=ROOT/'stage4_v2'",f"RUN=ROOT/'stage8_multi_experts/{branch}/run_v1'")
            if branch=='IL_v1':
                text=text.replace(" assert ident.startswith('b13_');script=", " priority=max(priority,150)\n assert ident.startswith('b13_');script=")
        # Every edit is task-private. Mainline/frozen prior code is never modified.
        if p.name in ['b13_il_library.py','b13_mixed_library.py']:
            text=text.replace("FIT=RUN/'expert_fitting/v2'","FIT=RUN/'expert_fitting'")
            text=text.replace('2*a.K+1','len(read(RUN/\'MULTI_SPEC.json\')[\'methods\'])*a.K+1').replace('2*K+1','len(read(RUN/\'MULTI_SPEC.json\')[\'methods\'])*K+1')
            at="if __name__=='__main__':"
            alias='\nfrom b13_multi_bank import Bank\nfrom b13_multiexpert import select\n' if p.name=='b13_il_library.py' else '\nfrom b13_multi_bank import Bank as MultiBank\nfrom b13_multiexpert import select\nclass Bank(MultiBank):\n def __init__(self,fold):super().__init__(K,fold)\n'
            assert at in text;text=text.replace(at,alias+'\n'+at)
            if p.name=='b13_il_library.py':text=text.replace("BASE/'DSW_GATE.json'","BASE/f'K{a.K}/DSW_GATE.json'")
        if p.name in ['b13_il_feedback.py','b13_il_feedback_merge.py']:
            text=text.replace('DOSES=[1.,1.5,2.]','DOSES=[1.,1.5]')
            text=text.replace('range(3)','range(len(DOSES))').replace('(3,a.K+1','(len(DOSES),a.K+1').replace('(3,384)','(len(DOSES),384)').replace('(3,5,k,k)','(len(DOSES),5,k,k)').replace('.repeat(3,0)','.repeat(len(DOSES),0)')
            text=text.replace(";assert np.array_equal(z['delta'][2],np.float32(2)*z['delta'][0])",'')
            text=text.replace('three_doses=True','two_doses=True').replace('THREE_DOSE','TWO_DOSE').replace('64*3*a.K*5','64*len(DOSES)*a.K*5')
            for marker in ['DSW_GATE','REAL16_GATE','FAST16_GATE','MIXED_POLICY_GATE']:
                text=text.replace("BASE/'"+marker+".json'","BASE/f'K{a.K}/"+marker+".json'")
            text=text.replace("ref(BASE/f'K{a.K}/MIXED_POLICY_GATE.json')","ref(BASE/f'K{a.K}/MIXED_POLICY_GATE.json')")
        if p.name in ['b13_il_v1_clean_library.py','b13_il_v1_clean_workflow.py']:
            text=text.replace("BASE=ROOT/'stage4_il_v1_clean'",'BASE=RUN').replace('[7,8,9,10]','[16,32]').replace('[1.,1.5,2.]','[1.,1.5]')
            text=text.replace("'expert_fitting/fold0/COMPLETE.json'","'expert_fitting/K16/fold0/COMPLETE.json'")
            text=text.replace('configs/IL_v1_clean/',f'stage8_multi_experts/{branch}/run_v1/configs/')
            text=text.replace('IL_V1_CLEAN_K',f'MULTI_{branch}_K').replace('b13_r080_clean_IL_v1',f'b13_multi_{branch}_library').replace('b13_r081_clean_IL_v1',f'b13_multi_{branch}_workflow').replace('b13_r081_clean_',f'b13_multi_{branch}_')
            text=text.replace('r080_clean_IL_v1_library_dispatched.json',f'multi_{branch}_library_dispatched.json').replace('r081_clean_IL_v1_workflow.json',f'multi_{branch}_workflow.json').replace('r081_clean_IL_v1_repeats.json',f'multi_{branch}_repeats.json')
            if rl:text=text.replace("'IL_V1'","'FRONT_CONTROL'")
        if p.name=='b13_il_accept.py':
            text=text.replace('[7,8,9,10]','[16,32]').replace('[1.,1.5,2.]','[1.,1.5]').replace("['L1','L15','L2']","['L1','L15']").replace('configs/IL_v2/',f'stage8_multi_experts/{branch}/run_v1/configs/')
        if p.name=='b13_il_v1_clean_workflow.py':
            text=text.replace('ALL12','ALL4').replace('all12','all4')
        compile(text,str(code/p.name),'exec');(code/p.name).write_text(text)
    (code/'PLAN_SNAPSHOT.md').write_text((ROOT/'PLAN.md').read_text())
    atomic(base/'CODE_BUILD.json',dict(status='BUILT_B13_PRIVATE_IMMUTABLE_MULTI_CONTEXT',time=stamp(),branch=branch,source_code=str(source_code),files={p.name:sha(p) for p in code.glob('*.py')},private_RUN=str(base),mainline_files_not_changed=True),True)
    print('MULTI_CONTEXT_BUILT',branch,code,flush=True)


def fit(a):
    environment(f'multi_fit/{spec()["branch"]}/{a.K}/{a.fold}','v2');check_code()
    finished=RUN/f'expert_fitting/K{a.K}/fold{a.fold}/COMPLETE.json'
    if finished.exists():
        assert read(finished)['status']=='FITTED_B13_MULTIK_PROPOSALS'
        return
    import numpy as np,torch
    from b13_il_experts_v2 import modules
    torch.set_num_threads(1);geo,ops=modules();geo.K_MENU=tuple(range(1,33))
    p=read(RUN/'expert_fitting/PAIRS.json');z=np.load(p['artifact']['path']);rows=p['rows'];sessions=sorted({r['session'] for r in rows});np.random.default_rng(20261113).shuffle(sessions);folds={s:i%5 for i,s in enumerate(sessions)}
    take=np.array([i for i,r in enumerate(rows) if a.fold<0 or folds[r['session']]!=a.fold]);held=np.array([i for i,r in enumerate(rows) if a.fold>=0 and folds[r['session']]==a.fold])
    f=z['base'][take];s=z['teacher'][take];d=s-f
    rms=z['source_fulltoken_RMS'][take] if spec()['branch']=='RL_v1' else np.sqrt(np.square(d).mean(1))
    space=geo.fit_space(f,s,rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE'
    B=space['basis'];g=geo.geometry(B,dict(view='valid_shared384'),np.full(len(take),.5),d,rms)
    cl=geo.cluster(g,'C_to_P',a.K,[rows[i]['token'] for i in take],[rows[i]['session'] for i in take],hashlib.sha256((p['artifact']['sha256']+'|'+str(a.fold)).encode()).hexdigest())
    assert cl['status']=='VALID_DIRECTION_CLUSTER',cl['status']
    D0=float(np.median(rms));experts=[]
    for k in range(a.K):
        ix=np.flatnonzero(cl['labels']==k);assert len(ix)>0
        F=f[ix]@B;S=s[ix]@B;dd=S-F;unit=dd/np.maximum(np.linalg.norm(dd,axis=1,keepdims=True),1e-12);center=unit.mean(0);centroid=center/max(float(np.linalg.norm(center)),1e-12)*D0*np.sqrt(384.)
        saved=None;curve=[]
        if 'mlp' in spec()['methods']:
            training=ops.MLPTrainingSession(ops.paired_rows(F,S),D0,20261113+k,'cpu')
            for step in range(2000):
                value=training.step()
                if step%200==0:curve.append({key:v for key,v in value.items() if key!='batch_indices'})
            saved=training.snapshot()
        experts.append(dict(cluster=k,mean=dd.mean(0),centroid_D0=centroid,MLP=saved,qualified_indices=take[ix],sessions=sorted({rows[take[j]]['session'] for j in ix}),curve=curve))
    payload=dict(basis=B,center=space['center'],space=space,cluster=cl,D0=D0,experts=experts,fit_indices=take,held_indices=held,folds=folds,view=dict(view='valid_shared384'))
    out=RUN/f'expert_fitting/K{a.K}/fold{a.fold}';out.mkdir(parents=True,exist_ok=True);dest=out/'PROPOSALS.pkl'
    with dest.open('xb') as stream:pickle.dump(payload,stream,protocol=pickle.HIGHEST_PROTOCOL)
    atomic(out/'COMPLETE.json',dict(status='FITTED_B13_MULTIK_PROPOSALS',time=stamp(),K=a.K,fold=a.fold,fit_pairs=len(take),held_pairs=len(held),methods=spec()['methods'],cluster_pairs=np.bincount(cl['labels'],minlength=a.K).tolist(),cluster_sessions=[len(e['sessions']) for e in experts],source=ref(RUN/'expert_fitting/PAIRS.json'),artifact=ref(dest),rank=48,order='C_to_P'),True)


def fit_pack(a):
    check_code();folder=RUN/f'expert_fitting/K{a.K}/launch';folder.mkdir(parents=True,exist_ok=True);children=[]
    for fold in [-1,0,1,2,3,4]:
        log=(folder/f'fold{fold}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit','--K',str(a.K),'--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT);children.append((child,log,fold))
    errors=[]
    for child,log,fold in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(fold=fold,returncode=rc))
    assert not errors,errors
    atomic(RUN/f'expert_fitting/K{a.K}/COMPLETE.json',dict(status='FITTED_B13_MULTIK_SIX_FOLDS',time=stamp(),K=a.K,folds=[ref(RUN/f'expert_fitting/K{a.K}/fold{f}/COMPLETE.json') for f in [-1,0,1,2,3,4]]),True)


def prepare_data():
    check_code();import numpy as np
    p=read(RUN/'expert_fitting/PAIRS.json');meta=read(NV/'resources/DATA.json');pairs=p['rows'];qualified=[int(r['global_index']) for r in pairs]
    fit=pickle.loads(Path(read(RUN/'expert_fitting/K16/fold0/COMPLETE.json')['artifact']['path']).read_bytes());folds=fit['folds'];v2=spec()['branch']=='IL_v2'
    if v2:
        original=ROOT/'stage4_v2';old=read(original/'library_search/v1/CASES.json');mapping={c['global_index']:c for c in old['cases']}
        normal=[c['global_index'] for c in old['cases'] if not c['is_S0_failure']][:max(64,len(qualified)//4)]
        cases=[]
        for i in qualified+normal:
            c=dict(mapping[i]);c['fold']=folds.get(c['session'],int(hashlib.sha256(c['session'].encode()).hexdigest()[:8],16)%5);cases.append(c)
        atomic(RUN/'library_search/v1/CASES.json',dict(old,cases=cases,scenes=len(cases),failures=len(qualified),normal_reference=len(normal),K_menu=[16,32],strength_menu=[1.,1.5],families=spec()['methods'],source_validation=ref(original/'library_search/v1/CASES.json'),validation='qualified-pair OOF + proportional natural success reference; independent per-cluster selection'),True)
        full=read(original/'full_feedback/v1/CASES.json')
        atomic(RUN/'full_feedback/v1/CASES.json',dict(full,K_menu=[16,32],doses=[1.,1.5],exact_base_manifest_reuse=ref(original/'full_feedback/v1/CASES.json')),True)
    else:
        rl=spec()['branch']=='RL_v1'
        if rl:
            src=W/'1028-drivor_trajectory_selection_batch8';plans=np.load(src/'cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r');values=np.load(src/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r')
            folder=RUN/'base';folder.mkdir(exist_ok=True);np.save(folder/'TRAJECTORIES.npy',np.asarray(plans[:,0]));np.save(folder/'COMPONENTS.npy',np.asarray(values[:,0]));behavior=dict(trajectory_path=str(folder/'TRAJECTORIES.npy'),components_path=str(folder/'COMPONENTS.npy'))
        else:
            original_behavior=read(ROOT/'stage4_il_v1_clean/base/COMPLETE.json')
            behavior={k:original_behavior[k] for k in ['trajectory_path','components_path']}
        atomic(RUN/'base/COMPLETE.json',dict(status='REUSED_B13_MULTIK_EXACT_BASE',time=stamp(),**behavior),True)
        truth=np.load(behavior['components_path'],mmap_mode='r');normal=sorted([i for i in meta['indices']['TRAIN'] if truth[i,0,0]>=.7],key=lambda i:hashlib.sha256(('b13-multik-normal|'+meta['rows'][i]['token']).encode()).hexdigest())[:max(64,len(qualified)//4)]
        cases=[]
        for r in meta['rows']:
            c=dict(r,domain='REAL_REPLAY',identity='REAL|'+r['token'],fold=folds.get(r['session'],int(hashlib.sha256(r['session'].encode()).hexdigest()[:8],16)%5))
            old='/mnt/sjc_workspace/ReCogDrive/'
            if c['metric_cache'].startswith(old):c['metric_cache']=str(W/c['metric_cache'][len(old):])
            cases.append(c)
        teacher=np.load(read(W/'1101-repair_selection_integration_batch11/stage4/teacher32/COMPLETE.json')['result']['path'])['indices'].tolist()
        atomic(RUN/'DATA.json',dict(status='READY_B13_IL_V1_METHOD_DATA',time=stamp(),rows=cases,indices=dict(meta['indices'],TRAIN_ALL=meta['indices']['TRAIN']),teacher_indices=teacher,only_real_TRAIN=True),True)
        atomic(RUN/'base/behavior/COMPLETE.json',dict(status='REUSED_B13_MULTIK_EXACT_BASE_BEHAVIOR',time=stamp(),scenes=115434,**behavior),True)
        common=RUN/'library/CASES.json';atomic(common,dict(status='READY_B13_IL_V1_LIBRARY_CASES',time=stamp(),cases=cases,OOF_indices=qualified+normal,OOF_engineering=qualified[:32]+normal[:32],full_engineering=qualified[:32]+normal[:32],failures=len(qualified),normal_reference=len(normal),failure_population_weight=len(qualified)/len(meta['indices']['TRAIN']),teacher_indices=teacher,indices=dict(meta['indices'],TRAIN_ALL=meta['indices']['TRAIN']),K_menu=[16,32],strength_menu=[1.,1.5]),True)
        for K in [16,32]:
            for label in ['screen','L1','L15']:
                root=RUN/f'library/K{K}/{label}';root.mkdir(parents=True,exist_ok=True);(root/'CASES.json').symlink_to(common)
    atomic(RUN/'DATA_READY.json',dict(status='READY_B13_MULTIK_VALIDATION_AND_FULL_DATA',time=stamp(),branch=spec()['branch'],qualified_pair_validation=len(qualified),normal_reference=len(normal),normal_reference_proportional=True),True)


def select(a):
    check_code();import numpy as np
    from b13_il_library import canonical_permutation
    protocol=spec();K=a.K;methods=protocol['methods'];M=len(methods);v2=protocol['branch']=='IL_v2'
    pair=read(RUN/'expert_fitting/PAIRS.json');z=np.load(pair['artifact']['path']);where={int(r['global_index']):j for j,r in enumerate(pair['rows'])};deltas=z['teacher']-z['base'];perms={f:canonical_permutation(K,f) for f in [-1,0,1,2,3,4]};payloads={f:pickle.loads(Path(read(RUN/f'expert_fitting/K{K}/fold{f}/COMPLETE.json')['artifact']['path']).read_bytes()) for f in range(5)}
    if v2:
        root=RUN/'library_search/v1';m=read(root/'CASES.json');cases=m['cases'];raw=[]
        for c in cases:
            p=read(root/f'K{K}/formal/cases'/c['token']/'COMPLETE.json');pack=np.load(p['arrays']['path']);raw.append((c['global_index'],pack['marginal'].mean(1)))
        indices=[c['global_index'] for c in cases];case_map={c['global_index']:c for c in cases}
    else:
        import b13_mixed_library as kernel
        kernel.BASE=RUN;kernel.LIB=RUN/f'library/K{K}/screen';kernel.K=K;kernel.FIT_ROOT=RUN/'expert_fitting';root=kernel.LIB;m=read(root/'CASES.json');case_map={c['global_index']:c for c in m['cases']};indices=m['OOF_indices'];raw=[]
        for receipt in kernel.chunks('OOF',a.world):
            pack=np.load(receipt['result']['path'])
            raw.extend((int(i),pack['components'][j,...,0].mean(1)*100) for j,i in enumerate(pack['indices']))
    assert len(raw)==len(indices) and {i for i,_ in raw}==set(indices)
    matrix=[];owners=[]
    for i,values in sorted(raw):
        c=case_map[i];fold=c['fold'];p=perms[fold];columns=[0]+[1+method*K+j for method in range(M) for j in p];matrix.append(values[columns]);owner=-1
        if i in where:
            q=deltas[where[i]];q=q/max(float(np.linalg.norm(q)),1e-12);actual=int(np.argmax(payloads[fold]['cluster']['centers']@q));owner=p.index(actual)
            assert where[i] not in set(payloads[fold]['fit_indices'].tolist())
        owners.append(owner)
    sorted_ids=np.array(sorted(indices));matrix=np.asarray(matrix);owners=np.array(owners);selected=[];records=[]
    for k in range(K):
        own=owners==k;cols=[1+method*K+k for method in range(M)];gains=matrix[:,cols]-matrix[:,0,None]
        scores=gains[own].mean(0) if own.any() else np.full(M,-1e30);winner=int(scores.argmax()) if own.any() else 0
        selected.append(winner);records.append(dict(cluster=k,own_validation_cases=int(own.sum()),own_method_gain=scores.tolist(),selected=methods[winner],no_own_held_cases=not bool(own.any()),normal_method_gain=gains[owners<0].mean(0).tolist(),other_cluster_method_gain=gains[(owners>=0)&~own].mean(0).tolist()))
    slots=[0]+[1+perms[-1][k]+selected[k]*K for k in range(K)];artifact=npz(root/f'K{K}_INDEPENDENT_RESPONSE.npz',indices=sorted_ids,response=matrix,owner=owners)
    result=dict(time=stamp(),K=K,families=[methods[j] for j in selected],slots=slots,permutations={str(f):v for f,v in perms.items()},cluster_validation=records,matrix=artifact,uses_TUNE_or_TEST=False,independent_per_cluster=True,no_combination_search=True,screening_dose=1.5,strength_menu=[1.,1.5],normal_harm_separate_not_veto=True)
    if v2:atomic(root/f'K{K}/BANK_SELECTION_CANONICAL.json',dict(result,status='FROZEN_B13_IL_OOF_OPERATOR_LIBRARY_CANONICAL'),True)
    else:atomic(root/'BANK_SELECTION.json',dict(result,status='FROZEN_B13_MIXED_NEW_BASE_OPERATOR_BANK'),True)
    print('MULTIK_INDEPENDENT_CLUSTERS_FROZEN',K,collections.Counter(result['families']),flush=True)


def configurations(a):
    check_code();v2=spec()['branch']=='IL_v2';paths=[]
    for l,dose in enumerate([1.,1.5]):
        label='L1' if dose==1 else 'L15'
        source=RUN/f'full_feedback/v1/K{a.K}/merged/v1/L{l}/COMPLETE.json' if v2 else RUN/f'library/K{a.K}/{label}/merged/COMPLETE.json'
        d=read(source);assert d['scenes']==115434 and d['K']==a.K
        for seed_value in [20261026,20261027,20261028]:
            if v2:
                name=f'MULTI_IL_v2_K{a.K}_{label}_S{seed_value}'
                arrays=d['arrays'];cfg=dict(feedback=str(source),delta_path=arrays['delta'])
            else:
                name=f'MULTI_{spec()["branch"]}_K{a.K}_{label}_S{seed_value}'
                cfg=dict(delta_path=d['delta_path'],trajectory_path=d['trajectory_path'],components_path=d['components_path'])
            cfg.update(name=name,K=a.K,base_family='IL_V2' if v2 else 'FRONT_CONTROL' if spec()['branch']=='RL_v1' else 'IL_V1',course='DIRECT3',seed=seed_value,epochs=4,global_batch=32,learning_rate=1e-5,reset_optimizer_at=[1,3],lambda_fixed=dose,workflow_root=str(RUN/'workflow'),behavior_teacher=str(source),driver_conditions=str(RUN/'input_cache/COMPLETE.json'),native_head_source=str(RUN/'behavior_teacher/COMPLETE.json'),teacher_count=32768,view='current front only',no_CEM=True,no_synthetic=True,source_protocol=ref(RUN/'MULTI_SPEC.json'),initialization='declared native current Base G plus zero noise adapter; native DrivoR attention and six heads')
            path=RUN/f'configs/K{a.K}_{label}_S{seed_value}.json';atomic(path,cfg,True);paths.append(str(path))
    atomic(RUN/f'workflow/K{a.K}_CONFIGS.json',dict(status='READY_B13_MULTIK_FRESH_CONFIGS',time=stamp(),K=a.K,configs=paths),True)


def oof_gate(a):
    check_code();import numpy as np
    m=read(RUN/'library_search/v1/CASES.json');cases=m['cases'][:1 if a.phase=='DSW' else 64];scope='DSW' if a.phase=='DSW' else 'real16';count=len(spec()['methods'])*a.K+1
    for c in cases:
        d=read(RUN/f'library_search/v1/K{a.K}/{scope}/cases'/c['token']/'COMPLETE.json');z=np.load(d['arrays']['path'])
        assert z['components'].shape==(count,5,6) and np.isfinite(z['components']).all() and np.isfinite(z['marginal']).all() and np.isfinite(z['delta']).all()
        p=pickle.loads(Path(read(RUN/f'expert_fitting/K{a.K}/fold{c["fold"]}/COMPLETE.json')['artifact']['path']).read_bytes())
        fit=read(RUN/'expert_fitting/PAIRS.json');assert c['session'] not in {fit['rows'][int(i)]['session'] for i in p['fit_indices']}
    atomic(RUN/f'library_search/v1/K{a.K}/{scope}_SEMANTIC_GATE.json',dict(status='PASS_B13_MULTIK_OOF_'+scope.upper(),time=stamp(),K=a.K,scenes=len(cases),candidates=count,session_holdout_checked=True),True)


def config_path(K,dose,s):return RUN/f'configs/K{K}_{"L1" if dose==1 else "L15"}_S{s}.json'


def aux_smoke(a):
    cfg=read(config_path(a.K,1.5,20261026));environment(f'multik_aux_smoke/{a.K}');check_code()
    import numpy as np,torch
    from b13_v1_core import Data,make_model
    from b10_driver_teacher import sample_chain
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;data=Data(cfg);ids=[int(i) for i in data.ids[:2]];e={k:v.cuda() for k,v in data.batch(ids).items()};m=make_model(cfg).cuda();before=m.frozen_hash();o=m(e);loss=16*(o['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward();gradient=torch.nn.utils.clip_grad_norm_([p for p in m.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True);assert gradient>0 and torch.isfinite(loss)
    rows=read(NV/'resources/DATA.json')['rows'];errors=[]
    with torch.no_grad():
        for j,i in enumerate(ids):
            for k in [0,1,a.K]:
                states,_=sample_chain(m.head,e['z'][j:j+1]+e['mask'][j:j+1].float()[...,None]*e['delta'][j:j+1,k,None],e['aux'][j:j+1],rows[i]['token'],noise=0)
                error=float((states[2]-e['target'][j,k]).abs().max());assert error<1e-6;errors.append(error)
    assert m.frozen_hash()==before
    atomic(RUN/f'workflow/engineering/K{a.K}/DSW_GATE.json',dict(status='PASS_B13_MULTIK_A_DSW',time=stamp(),K=a.K,loss=float(loss),gradient=float(gradient),teacher_errors=errors,frozen_unchanged=True),True)


def aux_gate(a):
    check_code();cfg=read(config_path(a.K,1.5,20261026));run=RUN/'workflow/runs'/cfg['name']/'real16';assert read(run/'COMPLETE.json')['engineering_only']
    for epoch in range(1,5):
        p=run/f'epoch{epoch}';d=read(p/'COMPLETE.json');ranks=[read(p/f'rank{r:02d}_FINAL.json') for r in range(16)]
        assert d['calls']==3 and len({r['weights_sha256'] for r in ranks})==1 and any(t['gradient']>0 for t in d['trace'])
    atomic(RUN/f'workflow/engineering/K{a.K}/REAL16_GATE.json',dict(status='PASS_B13_MULTIK_A_REAL16',time=stamp(),K=a.K,ranks=16,calls=3),True)


def score_pack(a):
    check_code();v2=spec()['branch']=='IL_v2';configs=[config_path(a.K,d,20261026) for d in [1.,1.5]] if a.phase=='first' else [config_path(g['K'],g['dose'],s) for g in read(RUN/'workflow/SHORTLIST.json')['models'] for s in [20261027,20261028]]
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=len(configs);folder=RUN/'workflow/score_packs'/(f'first_K{a.K}' if a.phase=='first' else 'repeats');folder.mkdir(parents=True,exist_ok=True);children=[]
    for j,path in enumerate(configs):
        cfg=read(path);assert read(RUN/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434
        log=(folder/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/('b13_il_score.py' if v2 else 'b13_v1_score.py')),'--config',str(path)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,cfg['name']))
    errors=[]
    for child,log,name in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(name=name,returncode=rc))
    assert not errors,errors
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_MULTIK_SCORER_PACK',time=stamp(),models=[c[2] for c in children],one_training_per_GPU=True),True)


def check_model(cfg):
    if spec()['branch']=='IL_v2':
        from b13_il_accept import check_model as implementation
    else:
        from b13_il_v1_clean_workflow import check_model as implementation
    return implementation(cfg)


def first():
    check_code();v2=spec()['branch']=='IL_v2';models=[check_model(read(config_path(k,d,20261026))) for k in [16,32] for d in [1.,1.5]];key='TUNE_ePDMS' if v2 else 'TUNE_PDMS'
    selected=[max([m for m in models if m['K']==k],key=lambda m:(m[key],-m['dose'])) for k in [16,32]]
    atomic(RUN/'workflow/FIRST_SEED_ACCEPTANCE.json',dict(status='PASS_B13_MULTIK_ALL4_FIRST_SEED',time=stamp(),models=models,full_TRAIN_TUNE_TEST=True,independent_branch=spec()['branch']),True)
    atomic(RUN/'workflow/SHORTLIST.json',dict(status='FROZEN_B13_MULTIK_ONE_DOSE_PER_K_BY_TUNE',time=stamp(),models=[dict(K=m['K'],dose=m['dose'],TUNE=m[key]) for m in selected],uses_TEST=False,both_K_retained=True),True)


def repeat_dispatch():
    check_code();code=Path(__file__).parent;tasks=[];pred=[];prefix='b13_multi_'+spec()['branch']+'_repeats'
    for g in read(RUN/'workflow/SHORTLIST.json')['models']:
        for s in [20261027,20261028]:
            path=config_path(g['K'],g['dose'],s);cfg=read(path);name=cfg['name'];ready=[need(RUN/'workflow/SHORTLIST.json','FROZEN_B13_MULTIK_ONE_DOSE_PER_K_BY_TUNE')]
            tasks.append(submit(prefix+'_'+name+'_A',code/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,needs=ready,priority=81))
            tasks.append(submit(prefix+'_'+name+'_prediction',code/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,needs=[need(RUN/'workflow/runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=82));pred.append(need(RUN/'workflow/predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit(prefix+'_FH',code/'b13_multiexpert.py',['score_pack','--phase','repeats'],gpu=4,cpu=48,needs=pred,priority=83))
    tasks.append(submit(prefix+'_final',code/'b13_multiexpert.py',['final'],cpu=32,needs=[need(RUN/'workflow/score_packs/repeats/COMPLETE.json','COMPLETE_B13_MULTIK_SCORER_PACK')],priority=70))
    atomic(ROOT/f'resources/submissions/multi_{spec()["branch"]}_repeats.json',dict(time=stamp(),tasks=tasks,uses_TEST=False),True)


def final():
    check_code();import numpy as np
    v2=spec()['branch']=='IL_v2';metric='ePDMS' if v2 else 'PDMS';tune='TUNE_'+metric;groups=[]
    for g in read(RUN/'workflow/SHORTLIST.json')['models']:
        models=[check_model(read(config_path(g['K'],g['dose'],s))) for s in [20261026,20261027,20261028]];statistics={}
        for pop in ['TRAIN','TUNE','TEST']:
            rows=[next(r for r in m['rows'] if r['main'] and r['population']==pop) for m in models];values=np.array([r[metric] for r in rows]);base=rows[0]['Base_'+metric]
            statistics[pop]=dict(mean=float(values.mean()),training_seed_SD=float(values.std(ddof=1)),values=values.tolist(),Base=base,delta=float(values.mean()-base))
        groups.append(dict(K=g['K'],dose=g['dose'],models=models,statistics=statistics))
    main=max(groups,key=lambda g:(g['statistics']['TUNE']['mean'],-g['K']));representative=max(main['models'],key=lambda m:m[tune])
    atomic(RUN/'workflow/FINAL_ACCEPTANCE.json',dict(status='PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS',time=stamp(),branch=spec()['branch'],groups=groups,first_seed=ref(RUN/'workflow/FIRST_SEED_ACCEPTANCE.json'),main=main['K'],representative=representative['config'],all_full_TRAIN_TUNE_TEST=True,existing_main_reports_not_changed=True),True)
    print('MULTIK_BRANCH_FINALLY_ACCEPTED',spec()['branch'],flush=True)


def dispatch():
    check_code();code=Path(__file__).parent;prefix='b13_multi_'+spec()['branch'];tasks=[];v2=spec()['branch']=='IL_v2'
    for K in [16,32]:tasks.append(submit(prefix+f'_K{K}_fit',code/'b13_multiexpert.py',['fit_pack','--K',K],cpu=40,priority=70))
    fits=[need(RUN/f'expert_fitting/K{k}/COMPLETE.json','FITTED_B13_MULTIK_SIX_FOLDS') for k in [16,32]]
    tasks.append(submit(prefix+'_data',code/'b13_multiexpert.py',['prepare_data'],cpu=24,needs=fits,priority=70))
    for K in [16,32]:
        ready=[need(RUN/'DATA_READY.json','READY_B13_MULTIK_VALIDATION_AND_FULL_DATA')]
        if v2:
            search=RUN/'library_search/v1';entry=code/'b13_il_library.py';count=8
            tasks.append(submit(prefix+f'_K{K}_OOF_DSW',entry,['worker','--K',K,'--scope','DSW','--world',1],gpu=1,cpu=8,needs=ready,priority=72))
            # worker writes a common DSW marker; per-case receipt is the dependency.
            firstcase=read(ROOT/'stage4_v2/expert_fitting/v2/PAIRS.json')['rows'][0]['token']
            tasks.append(submit(prefix+f'_K{K}_OOF_DSW_gate',code/'b13_multiexpert.py',['oof_gate','--K',K,'--phase','DSW'],cpu=8,needs=[need(search/f'K{K}/DSW/cases'/firstcase/'COMPLETE.json','COMPLETE_B13_IL_OOF_OPERATOR_RESPONSE')],priority=70))
            tasks.append(submit(prefix+f'_K{K}_OOF_real16',entry,['pool','--K',K,'--scope','real16','--world',64],gpu=16,cpu=112,needs=[need(search/f'K{K}/DSW_SEMANTIC_GATE.json','PASS_B13_MULTIK_OOF_DSW')],priority=73))
            tasks.append(submit(prefix+f'_K{K}_OOF_real16_gate',code/'b13_multiexpert.py',['oof_gate','--K',K,'--phase','real16'],cpu=16,needs=[need(search/f'K{K}/real16/pools/00/COMPLETE.json','COMPLETE_B13_IL_OOF_LIBRARY_POOL')],priority=70))
            for q in range(count):tasks.append(submit(prefix+f'_K{K}_OOF{q}',entry,['pool','--K',K,'--pool',q,'--world',count*64],gpu=16,cpu=112,needs=[need(search/f'K{K}/real16_SEMANTIC_GATE.json','PASS_B13_MULTIK_OOF_REAL16')],priority=74))
            oof_done=[need(search/f'K{K}/formal/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_IL_OOF_LIBRARY_POOL') for q in range(count)]
        else:
            entry=code/'b13_il_v1_clean_library.py';screen=RUN/f'library/K{K}/screen'
            tasks.append(submit(prefix+f'_K{K}_OOF_DSW',entry,['worker','--K',K,'--scope','DSW_OOF','--world',1],gpu=1,cpu=8,needs=ready,priority=72))
            tasks.append(submit(prefix+f'_K{K}_OOF_DSW_gate',entry,['gate','--K',K,'--scope','DSW_OOF'],cpu=8,needs=[need(screen/'DSW_OOF/workers/000/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_RANK')],priority=70))
            tasks.append(submit(prefix+f'_K{K}_OOF_real16',entry,['pool','--K',K,'--scope','real16OOF','--world',64],gpu=16,cpu=112,needs=[need(screen/'DSW_OOF_GATE.json','PASS_B13_MIXED_LIBRARY_DSW')],priority=73))
            tasks.append(submit(prefix+f'_K{K}_OOF_real16_gate',entry,['gate','--K',K,'--scope','real16OOF'],cpu=12,needs=[need(screen/'real16OOF/pools/00/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL')],priority=70))
            count=8
            for q in range(count):tasks.append(submit(prefix+f'_K{K}_OOF{q}',entry,['pool','--K',K,'--scope','OOF','--pool',q,'--world',count*64],gpu=16,cpu=112,needs=[need(screen/'real16OOF_GATE.json','PASS_B13_MIXED_LIBRARY_REAL16')],priority=74))
            oof_done=[need(screen/f'OOF/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL') for q in range(count)]
        tasks.append(submit(prefix+f'_K{K}_choose_clusters',code/'b13_multiexpert.py',['select','--K',K,'--world',count*64],cpu=24,needs=oof_done,priority=70))
        if v2:
            selected=need(RUN/f'library_search/v1/K{K}/BANK_SELECTION_CANONICAL.json','FROZEN_B13_IL_OOF_OPERATOR_LIBRARY_CANONICAL');feedback=RUN/'full_feedback/v1';entry=code/'b13_il_feedback.py'
            tasks.append(submit(prefix+f'_K{K}_full_DSW',entry,['worker','--K',K,'--scope','DSW','--world',1],gpu=1,cpu=8,needs=[selected],priority=72))
            tasks.append(submit(prefix+f'_K{K}_full_real16',entry,['pool','--K',K,'--scope','real16','--world',64],gpu=16,cpu=112,needs=[need(feedback/f'K{K}/DSW_GATE.json','PASS_B13_IL_FULL_FEEDBACK_DSW')],priority=73))
            tasks.append(submit(prefix+f'_K{K}_full_real16_gate',entry,['gate','--K',K],cpu=16,needs=[need(feedback/f'K{K}/real16/pools/00/COMPLETE.json','COMPLETE_B13_IL_FULL_FEEDBACK_POOL')],priority=70))
            tasks.append(submit(prefix+f'_K{K}_fast16',entry,['pool','--K',K,'--scope','fast16','--world',64,'--fast'],gpu=16,cpu=112,needs=[need(feedback/f'K{K}/REAL16_GATE.json','PASS_B13_IL_FULL_FEEDBACK_REAL16')],priority=73))
            tasks.append(submit(prefix+f'_K{K}_fast16_gate',entry,['fast_gate','--K',K],cpu=16,needs=[need(feedback/f'K{K}/fast16/pools/00/COMPLETE.json','COMPLETE_B13_IL_FULL_FEEDBACK_POOL')],priority=70))
            tasks.append(submit(prefix+f'_K{K}_mixed_policy_gate',code/'b13_il_feedback_merge.py',['mixed_gate','--K',K],cpu=24,needs=[need(feedback/f'K{K}/REAL16_GATE.json','PASS_B13_IL_FULL_FEEDBACK_REAL16')],priority=70))
            for q in range(16):tasks.append(submit(prefix+f'_K{K}_full{q}',entry,['pool','--K',K,'--pool',q,'--world',1024,'--fast'],gpu=16,cpu=112,needs=[need(feedback/f'K{K}/FAST16_GATE.json','PASS_B13_IL_EXACT_SCORE_MEMO_REAL16'),need(feedback/f'K{K}/MIXED_POLICY_GATE.json','PASS_B13_IL_NEW_CANDIDATES_OFFICIAL_MIXED_POLICY')],priority=76))
            tasks.append(submit(prefix+f'_K{K}_merge',code/'b13_il_feedback_merge.py',['merge','--K',K],cpu=40,needs=[need(feedback/f'K{K}/formal/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_IL_FULL_FEEDBACK_POOL') for q in range(16)],priority=70))
            complete=[need(feedback/f'K{K}/MERGED.json','COMPLETE_B13_IL_TWO_DOSE_POLICY_CACHE')]
        else:
            entry=code/'b13_il_v1_clean_library.py';screen=RUN/f'library/K{K}/screen'
            tasks.append(submit(prefix+f'_K{K}_publish',entry,['publish','--K',K],cpu=8,needs=[need(screen/'BANK_SELECTION.json','FROZEN_B13_MIXED_NEW_BASE_OPERATOR_BANK')],priority=70));complete=[]
            for dose,label in [(1.,'L1'),(1.5,'L15')]:
                root=RUN/f'library/K{K}/{label}';key=prefix+f'_K{K}_{label}'
                tasks.append(submit(key+'_DSW',entry,['worker','--K',K,'--dose',dose,'--scope','DSW','--world',1],gpu=1,cpu=8,needs=[need(screen/'PUBLISHED.json','FROZEN_B13_IL_V1_SHARED_OPERATOR_FAMILIES')],priority=72))
                tasks.append(submit(key+'_DSW_gate',entry,['gate','--K',K,'--dose',dose,'--scope','DSW'],cpu=8,needs=[need(root/'DSW/workers/000/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_RANK')],priority=70))
                tasks.append(submit(key+'_real16',entry,['pool','--K',K,'--dose',dose,'--scope','real16','--world',64],gpu=16,cpu=112,needs=[need(root/'DSW_GATE.json','PASS_B13_MIXED_LIBRARY_DSW')],priority=73))
                tasks.append(submit(key+'_real16_gate',entry,['gate','--K',K,'--dose',dose,'--scope','real16'],cpu=12,needs=[need(root/'real16/pools/00/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL')],priority=70))
                for q in range(16):tasks.append(submit(key+f'_full{q}',entry,['pool','--K',K,'--dose',dose,'--pool',q,'--world',1024],gpu=16,cpu=112,needs=[need(root/'real16_GATE.json','PASS_B13_MIXED_LIBRARY_REAL16')],priority=76))
                tasks.append(submit(key+'_merge',entry,['merge','--K',K,'--dose',dose,'--world',1024],cpu=32,needs=[need(root/f'full/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL') for q in range(16)],priority=70));complete.append(need(root/'merged/COMPLETE.json','COMPLETE_B13_EXPANDED_NEW_BASE_FULL_REPAIR_BEHAVIOR'))
        tasks.append(submit(prefix+f'_K{K}_configs',code/'b13_multiexpert.py',['configurations','--K',K],cpu=16,needs=complete,priority=70))
        firstcfg=config_path(K,1.5,20261026)
        tasks.append(submit(prefix+f'_K{K}_A_DSW',code/'b13_multiexpert.py',['aux_smoke','--K',K],gpu=1,cpu=8,needs=[need(RUN/f'workflow/K{K}_CONFIGS.json','READY_B13_MULTIK_FRESH_CONFIGS')],priority=77))
        tasks.append(submit(prefix+f'_K{K}_A_real16',code/'b13_v1_launch.py',['launch','--config',firstcfg,'--scope','real16','--steps',2],gpu=16,cpu=80,needs=[need(RUN/f'workflow/engineering/K{K}/DSW_GATE.json','PASS_B13_MULTIK_A_DSW')],priority=78))
        tasks.append(submit(prefix+f'_K{K}_A_real16_gate',code/'b13_multiexpert.py',['aux_gate','--K',K],cpu=12,needs=[need(RUN/'workflow/runs'/f'MULTI_{spec()["branch"]}_K{K}_L15_S20261026'/'real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=70));pred=[]
        for dose in [1.,1.5]:
            path=config_path(K,dose,20261026);label='L1' if dose==1 else 'L15';name=f'MULTI_{spec()["branch"]}_K{K}_{label}_S20261026'
            tasks.append(submit(prefix+'_'+name+'_A',code/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,needs=[need(RUN/f'workflow/engineering/K{K}/REAL16_GATE.json','PASS_B13_MULTIK_A_REAL16')],priority=79))
            tasks.append(submit(prefix+'_'+name+'_prediction',code/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,needs=[need(RUN/'workflow/runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=80));pred.append(need(RUN/'workflow/predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
        tasks.append(submit(prefix+f'_K{K}_FH',code/'b13_multiexpert.py',['score_pack','--K',K],gpu=2,cpu=32,needs=pred,priority=81))
    tasks.append(submit(prefix+'_first',code/'b13_multiexpert.py',['first'],cpu=32,needs=[need(RUN/f'workflow/score_packs/first_K{k}/COMPLETE.json','COMPLETE_B13_MULTIK_SCORER_PACK') for k in [16,32]],priority=70))
    tasks.append(submit(prefix+'_repeat_dispatch',code/'b13_multiexpert.py',['repeat_dispatch'],cpu=8,needs=[need(RUN/'workflow/SHORTLIST.json','FROZEN_B13_MULTIK_ONE_DOSE_PER_K_BY_TUNE')],priority=71))
    atomic(ROOT/f'resources/submissions/multi_{spec()["branch"]}_initial.json',dict(time=stamp(),tasks=tasks,protocol=ref(RUN/'MULTI_SPEC.json'),independent_per_cluster_selection=True),True)
    print('MULTIK_INITIAL_TASK_GRAPH_SUBMITTED',spec()['branch'],len(tasks),flush=True)


def main():
    actions=['build','fit','fit_pack','prepare_data','select','configurations','oof_gate','aux_smoke','aux_gate','score_pack','first','repeat_dispatch','final','dispatch']
    p=argparse.ArgumentParser();p.add_argument('action',choices=actions);p.add_argument('--branch');p.add_argument('--K',type=int,choices=[16,32],default=16);p.add_argument('--fold',type=int,default=-1);p.add_argument('--world',type=int,default=256);p.add_argument('--phase',choices=['first','repeats','DSW','real16'],default='first');a=p.parse_args()
    fn=globals()[a.action]
    fn(a) if a.action in ['build','fit','fit_pack','select','configurations','oof_gate','aux_smoke','aux_gate','score_pack'] else fn()


if __name__=='__main__':main()
