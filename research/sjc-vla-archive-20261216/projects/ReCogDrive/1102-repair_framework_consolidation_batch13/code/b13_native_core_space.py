"""Native-core space controls: exact source protocol, distinct from the E1 study."""
from b13_common import *
import argparse, pickle, shutil

BASE = ROOT / 'stage3d_native_core_space_v1'
PROGRAM = W / '1024-representation_distillation_diagnosis_batch5/stage2/offline_library/full_six_evaluation/preparation/v2/programs/D_C8_original.json'
LIBRARIES = ['NATIVE_D64', 'NATIVE_FULL384'] + [f'INDEPENDENT_RANDOM384_S{s}' for s in [2026111401, 2026111402, 2026111403]]


def tree(path):
    import numpy as np, torch
    d = read(path)
    assert sha(d['arrays']['path']) == d['arrays']['sha256']
    arrays = np.load(d['arrays']['path'])
    def decode(n):
        kind = n['kind']
        if kind == 'scalar': return n['value']
        if kind in ['ndarray', 'torch_tensor']:
            x = arrays[n['member']].copy()
            return torch.from_numpy(x) if kind == 'torch_tensor' else x
        if kind == 'dict': return {decode(k): decode(v) for k, v in n['items']}
        if kind in ['list', 'tuple']:
            x = [decode(v) for v in n['items']]
            return tuple(x) if kind == 'tuple' else x
        raise ValueError(kind)
    return decode(d['tree'])


def store_pickle(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f: pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    return ref(path)


def source_assets():
    import numpy as np
    program = read(PROGRAM); bank = read(program['bank']['path'])
    inner_bank = read(bank['inner_bank']['path'])
    full_plan = read(bank['plan']['path']); inner_plan = read(full_plan['inner_plan']['path'])
    result = dict(program=program, bank=bank, full_plan=full_plan, inner_plan=inner_plan,
                  transfer=tree(bank['transfer']['path']), native_selected=[])
    for stage, source in [('INNER', inner_bank), ('ALLTRAIN', bank)]:
        state = tree(read(source['space']['path'])['artifact']['path'])
        cluster = tree(source['clustering']['path'])
        assert state['space']['rank'] == 48 and cluster['K'] == 8
        result[stage] = dict(state=state, cluster=cluster, bank=source)
    for slot in sorted(bank['selected_slots'], key=lambda r: r['old_slot']):
        result['native_selected'].append(dict(slot=slot['old_slot'], cluster=slot['new_cluster'],
            method=slot['selection']['method'], alpha=slot['selection']['alpha'], cap_D0=slot['selection']['cap_D0'],
            common=tree(slot['common']['path']),
            MLP=tree(slot['entry']['state']['path']) if slot['selection']['method'] == 'mlp' else None))
    return result


def prepare_sources():
    environment('native_core_space/source_audit', 'v2'); check_code()
    import numpy as np
    if (BASE / 'SOURCE_PROTOCOL_AUDIT.json').exists(): return
    a = source_assets(); meta = read(NV / 'resources/DATA.json'); full = a['ALLTRAIN']['state']; inner = a['INNER']['state']
    assert len(full['Q_indices']) == 1807 and len(inner['Q_indices']) == 1452
    train = set(meta['indices']['TRAIN']); tune = set(meta['indices']['TUNE']); test = set(meta['indices']['TEST'])
    assert set(full['Q_indices'].tolist()) <= train
    for stage in ['INNER', 'ALLTRAIN']:
        state = a[stage]['state']
        assert all(meta['rows'][int(i)]['token'] == token for i, token in zip(state['Q_indices'], state['tokens']))
        assert abs(float(np.median(state['actual_fulltoken_RMS'])) - state['D0']) < 1e-14
    cal = a['inner_plan']['cal_indices']; fit_sessions = set(a['inner_plan']['train_sessions'])
    cal_sessions = set(a['inner_plan']['calibration_group']['sessions'])
    assert len(cal) == 2021 and fit_sessions.isdisjoint(cal_sessions) and set(cal) <= train
    assert [s['method'] for s in a['native_selected']].count('mlp') == 2
    assert all(s['alpha'] == 2 and s['cap_D0'] == 2 for s in a['native_selected'])
    native_delta = np.load(W / '1027-route_information_diagnosis_batch7/stage3/cache/states_v1/DELTAS384.npy', mmap_mode='r')
    fixed = [s['slot']+1 for s in a['native_selected'] if s['method'] == 'centroid_D0']
    physical = np.sqrt(np.square(np.array(native_delta[:128, fixed], np.float64)).mean(-1))
    assert np.max(abs(physical - 2*full['D0'])) < 1e-6
    stored = store_pickle(BASE / 'sources/NATIVE_SOURCES.pkl', a)
    ordinary = read(a['full_plan']['data_proof']['path'])
    cases = read(ordinary['inputs']['path'])['cases']; categories = {int(r['index']):r['audit_category'] for r in cases}
    conditional = a['inner_plan']['calibration_group']['conditional_natural_mean_weight_per_sample']
    weights = np.array([conditional[categories[i]] for i in cal], np.float64)
    assert abs(weights.sum()-1) < 1e-12
    source_teacher = read(ROOT / 'stage2_strength/L15/merged/COMPLETE.json')
    teacher = np.load(source_teacher['teacher_final']['path'])['indices'].tolist()
    manifest = dict(status='READY_B13_NATIVE_CORE_SPACE_FEEDBACK_CASES', time=stamp(), cases=[dict(r,fold=0) for r in meta['rows']],
        CAL_indices=cal, CAL_weights=weights.tolist(), CAL_categories=[categories[i] for i in cal], teacher_indices=teacher,
        indices=meta['indices'], lambda_fixed=1.5, K=8, CAL_not_five_fold=True,
        CAL_noises=[0,1,2], final_noises=[0,1,2,3,4], sources=stored)
    atomic(BASE / 'FEEDBACK_CASES.json', manifest, True)
    atomic(BASE / 'SOURCE_PROTOCOL_AUDIT.json', dict(status='PASS_B13_NATIVE_CORE_SOURCE_PROTOCOL_AUDIT', time=stamp(),
        program=ref(PROGRAM), native_bank=a['program']['bank'], source_assets=stored,
        formal_main=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'), reference_TEST_three_seed=92.40739184664649,
        all_pairs=1807, inner_pairs=1452, inner_sessions=len(fit_sessions), calibration_scenes=2021,
        calibration_sessions=len(cal_sessions), source_index_token_identity=True, no_TUNE_TEST_pairs=True,
        D0=full['D0'], normalization='actual full-Token teacher RMS; uncentered normalized difference SVD',
        original_selection='INNER fit -> 2021 session-held CAL/S012/conditional natural weights -> two starts and two strict coordinate passes -> all1807 refit',
        intentional_restrictions='only centroid_D0 and mlp; alpha2 and cap2D0 fixed at formal settings; no historical 11-family or dose search',
        no_new_E1_fivefold_recipe=True, original_inner_and_full_cluster_members_reused=True,
        MLP_hidden={48:96,64:128,384:256}, MLP_updates=2000, MLP_recipe='unchanged native weighted equal-role paired MSE; tanh; AdamW1e-3; weight_decay.01; batch128; clip1',
        random_reference_fixed_slots=fixed, random_reference_physical_RMS_before_lambda=float(np.median(physical)),
        independent_random_directions_never_read_native_coefficients=True,
        previous_E1_study='stage3c_space_end_to_end: different pooled-RMS and fivefold selection recipe; retained as auxiliary, never main baseline'), True)
    print('NATIVE_CORE_SOURCE_AUDIT_PASS', full['D0'], flush=True)


def load_sources():
    p = read(BASE / 'SOURCE_PROTOCOL_AUDIT.json')['source_assets']
    return pickle.loads(Path(p['path']).read_bytes())


def fit(library, stage):
    environment('native_core_space/fit/'+library+'/'+stage, 'v2'); check_code()
    started=time.monotonic()
    import numpy as np, torch
    from b13_expert_fit import modules
    torch.set_num_threads(1); geo, ops = modules()
    from ol_l1_pilot_fitter_v1 import coordinates, initialization
    assets = load_sources(); source = assets[stage]; state = source['state']; cluster = source['cluster']
    rank = 64 if library == 'NATIVE_D64' else 384
    F, S, rms = state['fail_view'], state['success_view'], state['actual_fulltoken_RMS']
    if rank == 64:
        space = geo.fit_space(F,S,rms,'D','valid_shared384',64)
        assert space['status']=='VALID_SPACE' and np.max(abs(space['basis'][:,:48]-state['space']['basis']))<1e-10
    else:
        space = dict(status='FULL384_IDENTITY_NO_PROJECTION_NO_SVD',basis=np.eye(384),center=np.zeros(384),rank=384)
    B, center = space['basis'], space['center']; D0=state['D0']
    g=geo.geometry(B,state['view'],state['geometry']['fractions'],S-F,rms)
    recipe=dict(state['recipe'],rank=rank); seed_state=dict(state,recipe=recipe)
    seed_value=initialization(seed_state,8,'mlp'); experts=[]
    order=list(range(8)) if stage=='INNER' else assets['transfer']['old_to_new']
    selected=None if stage=='INNER' else read(BASE/f'feedback/{library}/BANK_SELECTION.json')['families']
    parameters=0;trained_MLPs=0
    for slot, k in enumerate(order):
        ix=np.flatnonzero(cluster['labels']==k); f=coordinates(F[ix],center,B); s=coordinates(S[ix],center,B)
        common=ops.algebra(f,s,g['coefficients'][ix],g['L'],D0,g['orders']['P_to_C']['no_direction'][ix])
        curve=[];snapshot=None
        if selected is None or selected[slot]=='mlp':
            session=ops.MLPTrainingSession(ops.paired_rows(f,s),D0,seed_value,'cpu')
            for update in range(2000):
                value=session.step()
                if update%200==0:curve.append({key:v for key,v in value.items() if key!='batch_indices'})
            assert session.recipe['hidden']=={64:128,384:256}[rank]
            snapshot=session.snapshot();trained_MLPs+=1;parameters=sum(v.numel() for v in session.model.parameters())
        experts.append(dict(slot=slot,cluster=k,centroid_D0=common['centroid_coefficients'],MLP=snapshot,
                            Q_indices=state['Q_indices'][ix],curve=curve))
    payload=dict(basis=B,center=center,space=space,cluster=cluster,D0=D0,experts=experts,
                 stage=stage,rank=rank,view=state['view'],fit_indices=state['Q_indices'],source_fulltoken_RMS=rms)
    out=BASE/'libraries'/library/('fold0' if stage=='INNER' else 'fold-1')
    saved=store_pickle(out/'PROPOSALS.pkl',payload)
    if not parameters:parameters=sum(v.numel() for v in ops.old.make_mlp(rank,0,'cpu').parameters())
    atomic(out/'COMPLETE.json',dict(status='FITTED_B13_NATIVE_CORE_SPACE_PROPOSALS',time=stamp(),library=library,stage=stage,rank=rank,
        artifact=saved,fit_pairs=len(F),cluster_members_exactly_reused=True,MLP_hidden={64:128,384:256}[rank],
        parameters_per_MLP=parameters,MLP_updates=2000,trained_MLPs=trained_MLPs,final_refit_only_selected_MLPs=stage=='ALLTRAIN',fulltoken_D0=D0,normalization_matches_core=True,
        no_projection=rank==384,CPU_fit_wall_seconds_including_source_IO=time.monotonic()-started,
        source=ref(BASE/'SOURCE_PROTOCOL_AUDIT.json')),True)
    print('NATIVE_CORE_SPACE_FIT_COMPLETE',library,stage,flush=True)


class Bank:
    def __init__(self,library,fold):
        import torch
        from b13_expert_fit import modules
        self.payload=pickle.loads(Path(read(BASE/f'libraries/{library}/fold{fold}/COMPLETE.json')['artifact']['path']).read_bytes())
        self.models=[]
        if 'fixed_vectors' in self.payload:return
        _,ops=modules()
        for expert in self.payload['experts']:
            saved=expert['MLP']
            if saved is None:self.models.append(None);continue
            model=ops.old.make_mlp(self.payload['basis'].shape[1],saved['seed'],'cpu')
            model.load_state_dict(saved['model']);model.eval().requires_grad_(False);self.models.append(model)

    def shifts(self,mean,dose=1.5):
        import numpy as np,torch
        p=self.payload
        if 'fixed_vectors' in p:return p['fixed_vectors'].copy()
        B=p['basis'];x=(np.asarray(mean,np.float64)-p['center'])@B;out=[np.zeros(384,np.float32)]
        for method in ['centroid_D0','mlp']:
            for k,expert in enumerate(p['experts']):
                q=expert['centroid_D0']
                if method=='mlp':
                    saved=expert['MLP']
                    if saved is None:q=np.zeros(B.shape[1],np.float64)
                    else:
                        value=torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
                        with torch.no_grad():q=self.models[k](value)[0].numpy().astype(np.float64)*saved['D0']
                shift=(2*q)@B.T;physical_RMS=float(np.sqrt(np.square(shift).mean()))
                shift*=min(1.,2*p['D0']/max(physical_RMS,1e-20));out.append((dose*shift).astype(np.float32))
        return np.stack(out)


def random_banks():
    check_code();import numpy as np
    audit=read(BASE/'SOURCE_PROTOCOL_AUDIT.json');D0=audit['D0'];reference=audit['random_reference_physical_RMS_before_lambda']
    assert abs(reference-2*D0)<1e-6
    for library in LIBRARIES[2:]:
        seed_value=int(library.rsplit('S',1)[-1]);rng=np.random.default_rng(seed_value)
        directions=rng.normal(size=(8,384));directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        requested=directions*(2*D0*np.sqrt(384.));physical=np.sqrt(np.square(requested).mean(1));requested*=np.minimum(1.,2*D0/physical)[:,None]
        vectors=np.r_[np.zeros((1,384)),1.5*requested].astype(np.float32)
        payload=dict(fixed_vectors=vectors,D0=D0,rank=384,construction_seed=seed_value)
        path=BASE/'libraries'/library/'fold-1';saved=store_pickle(path/'PROPOSALS.pkl',payload)
        atomic(path/'COMPLETE.json',dict(status='FITTED_B13_NATIVE_CORE_SPACE_PROPOSALS',time=stamp(),library=library,artifact=saved,
            independent_random_vectors=True,no_D48=True,no_original_coordinates=True,no_conditional_amplitude=True,
            fixed_physical_RMS=float(np.sqrt(np.square(vectors[1:].astype(np.float64)).mean(1)).mean()),
            alpha=2,cap_D0=2,lambda_fixed=1.5,construction_seed=seed_value),True)
        atomic(BASE/f'feedback/{library}/BANK_SELECTION.json',dict(status='FROZEN_B13_NATIVE_CORE_OPERATOR_BANK',time=stamp(),library=library,
            slots=list(range(9)),families=['independent_fixed_random384']*8,uses_TUNE_or_TEST=False,directions_selected_by_scores=False),True)
    atomic(BASE/'RANDOM_BANKS_READY.json',dict(status='READY_B13_THREE_INDEPENDENT_RANDOM384_BANKS',time=stamp(),libraries=LIBRARIES[2:]),True)


def calibration_select(a):
    check_code();import numpy as np, hashlib
    from b13_frontend_feedback import chunks
    manifest=read(BASE/'FEEDBACK_CASES.json');ids=manifest['CAL_indices'];lookup={i:j for j,i in enumerate(ids)}
    matrix=np.zeros((len(ids),17),np.float64);covered=np.zeros(len(ids),bool)
    for receipt in chunks(a.library,'CAL',a.world):
        z=np.load(receipt['result']['path']);assert z['components'].shape[1:]==(17,3,7)
        for j,i in enumerate(z['indices']):
            at=lookup[int(i)];assert not covered[at];covered[at]=True;matrix[at]=z['components'][j,...,0].mean(1)
    assert covered.all();weights=np.array(manifest['CAL_weights']);base=matrix[:,0];table=matrix[:,1:]
    actions=[dict(cluster=k,method=method,alpha=2.,cap_D0=2.) for method in ['centroid_D0','mlp'] for k in range(8)]
    canonical=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    def value(selection):
        cols=[p for p in selection if p>=0]
        return float(weights@np.maximum(base,table[:,cols].max(1))) if cols else float(weights@base)
    def pick(selection,k):
        current=value(selection);choices=[]
        for pos in [-1,k,k+8]:
            trial=selection.copy();trial[k]=pos;key=canonical(dict(Base=True,slot=k) if pos<0 else actions[pos])
            choices.append((value(trial),key,trial))
        winner=min(choices,key=lambda r:(-r[0],r[1]));return winner[2] if winner[0]>current else selection
    starts=[]
    for name in ['all_centroid','Base_greedy']:
        selection=list(range(8)) if name=='all_centroid' else [-1]*8
        if name=='Base_greedy':
            for k in range(8):selection=pick(selection,k)
        trace=[dict(stage='start',J=value(selection),positions=selection.copy())]
        for sweep in range(2):
            for k in range(8):selection=pick(selection,k)
            trace.append(dict(stage=f'coordinate_pass{sweep+1}',J=value(selection),positions=selection.copy()))
        starts.append(dict(start=name,J=value(selection),positions=selection,trace=trace))
    winner=min(starts,key=lambda r:(-r['J'],canonical([actions[p] if p>=0 else dict(Base=True,slot=k) for k,p in enumerate(r['positions'])])))
    families=['Base' if p<0 else actions[p]['method'] for p in winner['positions']]
    slots=[0]+[0 if p<0 else p+1 for p in winner['positions']]
    saved=npz(BASE/f'feedback/{a.library}/CAL_RESPONSE_MATRIX.npz',indices=np.array(ids),PDMS=matrix*100,weights=weights)
    atomic(BASE/f'feedback/{a.library}/BANK_SELECTION.json',dict(status='FROZEN_B13_NATIVE_CORE_OPERATOR_BANK',time=stamp(),library=a.library,
        slots=slots,families=families,selection=winner,starts=starts,source=saved,uses_TUNE_or_TEST=False,
        protocol='original INNER_CAL2021/S012/natural weights; two starts; two strict coordinate passes; final refit1807',
        menu=['centroid_D0','mlp'],alpha_fixed=2,cap_D0_fixed=2,lambda_fixed=1.5,
        no_fivefold=True,no_E1_baseline=True),True)
    print('NATIVE_CORE_CAL_FROZEN',a.library,families,flush=True)


def prepare_context():
    check_code();assert not (BASE/'CODE_BUILD.json').exists()
    source=Path(__file__).parent;code=BASE/'code';code.mkdir(parents=True,exist_ok=False)
    for p in source.glob('*.py'):
        text=p.read_text()
        if p.name=='b13_frontend_feedback.py':
            text=text.replace('from b13_frontend_fit import BASE,PROGRAM','from b13_native_core_space import BASE,PROGRAM')
            text=text.replace('OOF','CAL')
            text=text.replace('begin=time.monotonic();count=17 if oof else 9','begin=time.monotonic();count=17 if oof else 9;nnoise=3 if oof else 5')
            text=text.replace('count,5,8,3','count,nnoise,8,3').replace('count,5,7','count,nnoise,7')
            text=text.replace('old_truth[i,0];plans[j,0]=old_plans[i,0]','old_truth[i,0,:nnoise];plans[j,0]=old_plans[i,0,:nnoise]')
            text=text.replace('for n in range(5)','for n in range(nnoise)').replace('len(columns)*5','len(columns)*nnoise')
            text=text.replace('noises=5,scope=a.scope','noises=nnoise,scope=a.scope')
            text=text.replace('all_candidates_five_noises=True','all_candidates_five_noises=(nnoise==5),noise_indices=list(range(nnoise)),native_INNER_CAL=oof')
            text=text.replace("data['z'][data['mask']].mean(0)","data['z'][data['mask']].astype(np.float64).mean(0)")
            text=text.replace('count=17 if oof else 9\n','count=17 if oof else 9;nnoise=3 if oof else 5\n')
            text=text.replace("if __name__=='__main__':","from b13_native_core_space import Bank,calibration_select as select\n\nif __name__=='__main__':")
        elif p.name=='b13_frontend_workflow.py':
            text=(ROOT/'stage3c_space_end_to_end/code/b13_frontend_workflow.py').read_text()
            text=text.replace('from b13_frontend_fit import BASE','from b13_native_core_space import BASE')
            text=text.replace('configs/space_end_to_end/','configs/native_core_space_v1/')
        compile(text,str(code/p.name),'exec');(code/p.name).write_text(text)
    (code/'PLAN_SNAPSHOT.md').write_text((ROOT/'PLAN.md').read_text())
    atomic(BASE/'CODE_BUILD.json',dict(status='BUILT_B13_NATIVE_CORE_SPACE_IMMUTABLE_CONTEXT',time=stamp(),
        files={p.name:sha(p) for p in code.glob('*.py')},source=str(source),
        scoring_and_training_kernels_unchanged=True,calibration_not_E1_fivefold=True),True)
    print('NATIVE_CORE_PRIVATE_CONTEXT_PREPARED',flush=True)


def native_reconstruction_gate():
    environment('native_core_space/native_D48_reconstruction','v2');check_code()
    import numpy as np, torch
    from b13_il_library import Inputs
    from b13_expert_fit import modules
    _,ops=modules();a=load_sources();state=a['ALLTRAIN']['state'];B=state['space']['basis'];D0=state['D0']
    reader=Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json')
    old=np.load(W/'1027-route_information_diagnosis_batch7/stage3/cache/states_v1/DELTAS384.npy',mmap_mode='r')
    models={}
    for r in a['native_selected']:
        if r['MLP'] is not None:
            saved=r['MLP'];m=ops.old.make_mlp(48,saved['seed'],'cpu');m.load_state_dict(saved['model']);m.eval().requires_grad_(False);models[r['slot']]=m
    meta=read(BASE/'FEEDBACK_CASES.json');ids=[meta['indices'][p][j] for p in ['TRAIN','TUNE','TEST'] for j in [0,1,2,8]];errors=[]
    for i in ids:
        data=reader.one(i);mean=data['z'][data['mask']].astype(np.float64).mean(0);x=(mean-state['space']['center'])@B;values=[]
        for r in a['native_selected']:
            if r['method']=='centroid_D0':q=r['common']['centroid_coefficients']
            else:
                saved=r['MLP'];v=torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
                with torch.no_grad():q=models[r['slot']](v)[0].numpy().astype(np.float64)*saved['D0']
            raw=(2*q)@B.T;raw*=min(1.,2*D0/max(float(np.sqrt(np.square(raw).mean())),1e-20));values.append(raw.astype(np.float32))
        error=float(np.max(abs(np.array(values)-old[i,1:])));assert error<2e-5,(i,error);errors.append(dict(index=int(i),maximum_physical_shift_error=error))
    atomic(BASE/'NATIVE_D48_RECONSTRUCTION_GATE.json',dict(status='PASS_B13_NATIVE_D48_COORDINATES_POOLING_AND_PHYSICAL_RECONSTRUCTION',time=stamp(),
        comparisons=errors,native_core_weights_not_retrained=True,fulltoken_D0=D0,
        valid_token_pooling='FP64 mean over original valid post-interface tokens',
        native_alpha=2,native_cap_D0=2,lambda_applied_after_core_physical_cap=1.5,
        native_basis_normalization_source=ref(BASE/'SOURCE_PROTOCOL_AUDIT.json')),True)
    print('NATIVE_D48_RECONSTRUCTION_PASS',max(r['maximum_physical_shift_error'] for r in errors),flush=True)


def auxiliary_smoke(a):
    environment('native_core_space/aux_DSW/'+a.library);check_code();import torch
    from b13_v1_core import Data,make_model
    cfg=read(ROOT/f'configs/native_core_space_v1/{a.library}_S20261026.json');torch.set_num_threads(1)
    data=Data(cfg);model=make_model(cfg).cuda();e={k:v.cuda() for k,v in data.batch(data.ids[:2]).items()}
    before=model.frozen_hash();out=model(e);loss=16*(out['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward()
    grad=torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    assert grad>0 and torch.isfinite(loss) and model.frozen_hash()==before
    atomic(BASE/'workflow/engineering'/a.library/'DSW_GATE.json',dict(status='PASS_B13_NATIVE_CORE_FRESH_AUX_DSW',time=stamp(),
        loss=float(loss),gradient=float(grad),K=8,original_G_frozen=True),True)


def score_all():
    """Fifteen independent FH trainings, one per GPU, with unchanged kernels."""
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==15
    folder=BASE/'workflow/joint_FH_pack';folder.mkdir(parents=True,exist_ok=False);children=[]
    for j,library in enumerate(LIBRARIES):
        assigned=devices[3*j:3*j+3];log=(folder/(library+'.log')).open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_frontend_workflow.py'),'score_pack','--library',library],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(assigned)),stdout=log,stderr=subprocess.STDOUT)
        children.append((child,log,library,assigned))
    errors=[];rows=[]
    for child,log,library,assigned in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(library=library,returncode=rc))
        else:
            receipt=BASE/f'workflow/score_packs/{library}/COMPLETE.json';assert read(receipt)['status']=='COMPLETE_B13_FRONT_END_FRESH_SCORER_PACK'
            rows.append(dict(library=library,devices=assigned,source=ref(receipt)))
    assert not errors,errors
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_NATIVE_CORE_JOINT_FH_PACK',time=stamp(),libraries=rows,
        independent_models=15,one_training_per_GPU=True,no_training_stacked=True),True)


def finalize():
    check_code();import numpy as np
    from b13_report import write,table,e
    meta=read(NV/'resources/DATA.json');pops=['TRAIN','TUNE','TEST'];all_selected={};library_rows=[]
    def policy(cfg,pop):
        folder=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'))/'scorers'/cfg['name']/'formal';done=read(folder/'COMPLETE.json');epoch=done['main_epoch']
        candidates=[read(folder/f'epoch{n}/evaluation/TUNE/COMPLETE.json') for n in range(5)]
        assert epoch==max(candidates,key=lambda r:(r['PDMS'],-r['epoch']))['epoch']
        record=read(folder/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json');saved=np.load(record['result']['path'])
        assert np.array_equal(saved['indices'],np.array(meta['indices'][pop])) and np.array_equal(saved['choice'],saved['scores'].argmax(1))
        return saved['selected_per_noise'].mean(1),saved['choice'],record
    core_cfgs=[read(ROOT/f'configs/strength/L15_S{s}.json') for s in [20261026,20261027,20261028]]
    core={pop:np.stack([policy(cfg,pop)[0] for cfg in core_cfgs]).mean(0) for pop in pops}
    core_feedback=read(ROOT/'stage2_strength/L15/merged/COMPLETE.json');core_truth=np.load(core_feedback['components']['path'],mmap_mode='r')
    stats=[];all_ordinary={};assert abs(core['TEST'].mean()-92.40739184664649)<1e-10
    for library in LIBRARIES:
        proof=BASE/f'acceptance/{library}/COMPLETE.json';accepted=read(proof);assert len(accepted['models'])==3
        feedback=read(BASE/f'feedback/{library}/merged/COMPLETE.json');truth=np.load(feedback['components_path'],mmap_mode='r');models={pop:[] for pop in pops}
        for model in accepted['models']:
            cfg=read(model['config']['path']);wf=Path(cfg['workflow_root']);assert cfg['K']==8 and cfg['lambda_fixed']==1.5 and cfg['no_CEM'] and cfg['no_synthetic']
            for epoch in range(1,5):
                run=wf/'runs'/cfg['name']/f'formal/epoch{epoch}';a=read(run/'COMPLETE.json');assert a['calls']==3 and a['exposed']==32768
                ranks=[read(run/f'rank{r:02d}_FINAL.json') for r in range(16)];assert len({r['weights_sha256'] for r in ranks})==1 and any(t['gradient']>0 for t in a['trace'])
                fh=read(wf/'scorers'/cfg['name']/f'formal/epoch{epoch}/COMPLETE.json');assert fh['exposed']==85813 and any(t['gradient']>0 for t in fh['trace'])
            for pop in pops:
                selected,choice,record=policy(cfg,pop);ids=np.array(meta['indices'][pop]);actual=np.array(truth[ids,choice,:,0]).mean(1)*100
                assert abs(actual-selected).max()<1e-10 and abs(actual.mean()-record['PDMS'])<1e-10;models[pop].append(actual)
        summary={}
        for pop in pops:
            ids=np.array(meta['indices'][pop]);scores=np.stack(models[pop]);means=scores.mean(1);baseline=np.array(truth[ids,0,:,0]).mean(1)*100
            summary[pop]=dict(mean=float(means.mean()),seed_SD=float(means.std(ddof=1)),Base=float(baseline.mean()),delta_Base=float(means.mean()-baseline.mean()),
                              delta_formal_core=float(means.mean()-core[pop].mean()),Oracle=float(np.array(truth[ids,...,0]).mean(2).max(1).mean()*100))
            assert np.max(abs(baseline-np.array(core_truth[ids,0,:,0]).mean(1)*100))<1e-10
        stats.append(dict(library=library,statistics=summary,source=ref(proof)));all_ordinary[library]=models
    sessions=np.array([meta['rows'][i]['session'] for i in meta['indices']['TEST']]);unique=sorted(set(sessions));rng=np.random.default_rng(2026111494);comparisons=[]
    for label,keys in [('NATIVE_D64',['NATIVE_D64']),('NATIVE_FULL384',['NATIVE_FULL384']),('INDEPENDENT_RANDOM384',LIBRARIES[2:])]:
        selected=np.stack([np.stack(all_ordinary[key]['TEST']).mean(0) for key in keys]).mean(0);difference=selected-core['TEST']
        sums=np.array([difference[sessions==s].sum() for s in unique]);counts=np.array([(sessions==s).sum() for s in unique]);draw=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=4000)
        boot=(draw@sums)/(draw@counts);comparisons.append(dict(control=label,new_minus_formal_core=float(difference.mean()),session95CI=np.quantile(boot,[.025,.975]).tolist(),not_multiple_comparison_corrected=True))
    rows=[]
    for pop in pops:
        ids=np.array(meta['indices'][pop]);base=float(np.array(core_truth[ids,0,:,0]).mean()*100);oracle=float(np.array(core_truth[ids,...,0]).mean(2).max(1).mean()*100)
        rows.append(['正式原生D48',pop,f'{oracle:.4f}',f'{core[pop].mean():.4f}',f'{core[pop].mean()-base:+.4f}','+0.0000','基准'])
        for item in stats:
            r=item['statistics'][pop];rows.append([item['library'],pop,f"{r['Oracle']:.4f}",f"{r['mean']:.4f}",f"{r['delta_Base']:+.4f}",f"{r['delta_formal_core']:+.4f}",f"{r['seed_SD']:.4f}"])
    costs=[]
    for library in LIBRARIES[:2]:
        for stage,fold in [('INNER',0),('ALLTRAIN',-1)]:
            d=read(BASE/f'libraries/{library}/fold{fold}/COMPLETE.json');costs.append([library,stage,d['fit_pairs'],d['MLP_hidden'],d['parameters_per_MLP'],d['trained_MLPs'],f"{d['CPU_fit_wall_seconds_including_source_IO']:.1f}"])
    audit=read(BASE/'SOURCE_PROTOCOL_AUDIT.json')
    test_stats={r['library']:r['statistics']['TEST'] for r in stats}
    random_mean=float(np.mean([test_stats[n]['mean'] for n in LIBRARIES[2:]]))
    findings=(f"<p>正式D48核心TEST三seed均值<b>{core['TEST'].mean():.4f}</b>。同源纠偏后的D64为<b>{test_stats['NATIVE_D64']['mean']:.4f}</b>，全384维为<b>{test_stats['NATIVE_FULL384']['mean']:.4f}</b>；相对核心分别{test_stats['NATIVE_D64']['delta_formal_core']:+.4f}和{test_stats['NATIVE_FULL384']['delta_formal_core']:+.4f}分。它们仍优于Base，因此不能把“不超过D48”写成“高维或全维修复无效”。差异的统计支持程度见会话区间。</p>"
              f"<p>三个独立随机384偏置库各保留三训练seed，等权均值<b>{random_mean:.4f}</b>，比正式核心{random_mean-core['TEST'].mean():+.4f}分。该对照支持从配对数据获得的修复结构有实际价值；主库含条件MLP，随机库为固定偏置，不能把全部差距仅归因于子空间。</p>")
    sections=[('主要观察',findings),('统一比较的核心方法','<p>所有新结果直接与正式原生D48／K8／λ1.5／直接三步比较，三训练seed TEST均值92.4074。旧E1及旧D64／全维结果属于另一套pooled RMS和五折筛选配方，保留为辅助实验，不替代核心主方法。</p>'),
      ('完整普通与Oracle结果',table(['方案','人口','Oracle','普通三seed均值','ΔBase','Δ正式核心','seed SD'],rows)+'<p>普通策略只看S0辅助行为与单前视，选一个专家沿用S0—S4；Oracle先均分五噪声再事后固定选择。TRAIN为回测，TUNE用于选模，TEST为历史观察过的留出集；三seed均值不是在线集成。</p>'),
      ('恢复原生构库流程','<p>同1807对、同valid_shared384提取和FP64 Token汇聚；完整Token实际RMS归一化未中心化差分SVD，D0同源。复用原INNER和ALLTRAIN全384维方向K8簇成员及对应关系。先1452对内层拟合，在26会话2021例的S012反馈上按原自然权重、双起点和两次严格改进坐标选择冻结中心／MLP，再对1807对重拟合入选算子。不是另做五折。</p><p>按本次要求不重做历史全部算子与力度搜索：两族菜单、alpha2、cap2D0及λ1.5固定。D64采用64→128→64，全维采用384→256→384，属于空间及其配套算子的比较。</p>'),
      ('独立随机偏置是什么','<p>三个构库seed各独立生成八个384维高斯方向并归一化，对所有场景固定使用。不读取／搬运原专家修复坐标，不保留原角度或逐场景MLP变化，不限制到D48；幅度只按原生固定方向专家的实际物理RMS定标。全部构库seed和各自三个训练seed均保留。</p><p>它与以前“整体旋转原专家修复方向”的对照不同。原主库包含条件MLP，随机库全为固定偏置，因此不能把两者全部差异仅归因为子空间。已完成R6可作为固定结构的补充参照，仍不替代正式主比较。</p>'),
      ('波动与解释边界',table(['新方案','相对正式核心','会话描述性95%区间'],[[r['control'],f"{r['new_minus_formal_core']:+.4f}",f"[{r['session95CI'][0]:+.4f}, {r['session95CI'][1]:+.4f}]"] for r in comparisons])+'<p>会话区间以固定的已训练政策为条件，不包含重新构库和训练的全部变异，未作多重比较校正。完整Oracle、普通选择和配对拟合分别解释，不把坐标误差直接当作行为质量。</p>'),
      ('容量与构库成本',table(['方案','阶段','配对','MLP隐藏宽度','每MLP参数','拟合MLP数','CPU墙钟秒'],costs)+'<p>仅为本机任务内拟合与源资产读取墙钟，非GPU活跃时长或原图端到端延迟。选择器课程、候选数量和最终原动作执行次数保持不变。无原主库完整历史CPU计时，不编造构库加速倍数。</p>'),
      ('复核与历史边界','<details><summary>源协议、运行时重构和独立结果</summary><p>历史原生内层算子校准使用整体倍率1，再在正式训练中选定λ1.5；本轮仅在声明的最终λ1.5、中心／MLP两族中校准。两维度最终均选回与正式核心相同的六个中心方向及两个MLP槽，alpha、限幅和簇映射也一致。此配置等价性已独立核验，未声称重新执行全部历史搜索。</p>'+''.join('<p><code>'+e(p)+'</code></p>' for p in [BASE/'SOURCE_PROTOCOL_AUDIT.json',BASE/'NATIVE_D48_RECONSTRUCTION_GATE.json',BASE/'FINAL_BANK_CONFIGURATION_EQUIVALENCE.json',BASE/'PROTOCOL_DIFFERENCE_LEDGER.json',BASE/'CODE_BUILD.json'])+''.join('<p><code>'+e(r['source']['path'])+'</code></p>' for r in stats)+'<p>旧E1配方及随机整体转向：stage3c_space_end_to_end；本次所有数据、模型和任务采用新路径，未覆盖历史结果。</p></details>')]
    artifact=write('stage3d_native_core_space.html','正式核心对照：D64、全维与独立随机偏置',sections,finalizing=True,notice='本次五个新库、15个普通模型均完成完整TRAIN／TUNE／TEST及独立验收；唯一主比较为正式原生D48核心方法。')
    atomic(BASE/'FINAL_ACCEPTANCE.json',dict(status='PASS_B13_NATIVE_CORE_SPACE_FULL_END_TO_END_CONTROLS',time=stamp(),libraries=stats,comparisons=comparisons,
        formal_core={p:float(v.mean()) for p,v in core.items()},models=15,full_TRAIN_TUNE_TEST=True,
        native_source_protocol=ref(BASE/'SOURCE_PROTOCOL_AUDIT.json'),report=artifact),True)
    print('NATIVE_CORE_SPACE_FULL_ACCEPTANCE_PASS',artifact,flush=True)


def dispatch():
    check_code();code=Path(__file__).parent;prefix='b13_r094_native_core_space';tasks=[];all_predictions=[]
    ready=[need(BASE/'SOURCE_PROTOCOL_AUDIT.json','PASS_B13_NATIVE_CORE_SOURCE_PROTOCOL_AUDIT'),need(BASE/'NATIVE_D48_RECONSTRUCTION_GATE.json','PASS_B13_NATIVE_D48_COORDINATES_POOLING_AND_PHYSICAL_RECONSTRUCTION')]
    for library in LIBRARIES:
        guards=list(ready)
        if library in LIBRARIES[:2]:
            tasks.append(submit(prefix+'_'+library+'_INNER_fit',code/'b13_native_core_space.py',['fit','--library',library,'--stage','INNER'],cpu=32,needs=guards,priority=1))
            inner=need(BASE/f'libraries/{library}/fold0/COMPLETE.json','FITTED_B13_NATIVE_CORE_SPACE_PROPOSALS')
            tasks.append(submit(prefix+'_'+library+'_CAL_DSW',code/'b13_frontend_feedback.py',['worker','--library',library,'--scope','DSW_CAL','--world',1],gpu=1,cpu=12,needs=guards+[inner],priority=2))
            tasks.append(submit(prefix+'_'+library+'_CAL_real16',code/'b13_frontend_feedback.py',['pool','--library',library,'--scope','real16CAL','--world',64],gpu=16,cpu=112,needs=guards+[inner,need(BASE/f'feedback/{library}/DSW_CAL_GATE.json','PASS_B13_FRONT_END_FEEDBACK_DSW')],priority=3))
            tasks.append(submit(prefix+'_'+library+'_CAL_gate',code/'b13_frontend_feedback.py',['gate','--library',library,'--scope','real16CAL'],cpu=16,needs=[need(BASE/f'feedback/{library}/real16CAL/pools/00/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL')],priority=1))
            tasks.append(submit(prefix+'_'+library+'_CAL',code/'b13_frontend_feedback.py',['pool','--library',library,'--scope','CAL','--world',64],gpu=16,cpu=112,needs=[need(BASE/f'feedback/{library}/real16CAL_GATE.json','PASS_B13_FRONT_END_TRUE_FEEDBACK_REAL16')],priority=4))
            tasks.append(submit(prefix+'_'+library+'_select',code/'b13_frontend_feedback.py',['select','--library',library,'--world',64],cpu=24,needs=[need(BASE/f'feedback/{library}/CAL/pools/00/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL')],priority=1))
            selected=need(BASE/f'feedback/{library}/BANK_SELECTION.json','FROZEN_B13_NATIVE_CORE_OPERATOR_BANK')
            tasks.append(submit(prefix+'_'+library+'_ALLTRAIN_fit',code/'b13_native_core_space.py',['fit','--library',library,'--stage','ALLTRAIN'],cpu=32,needs=[selected],priority=1))
            guards+=[selected,need(BASE/f'libraries/{library}/fold-1/COMPLETE.json','FITTED_B13_NATIVE_CORE_SPACE_PROPOSALS')]
        else:guards+=[need(BASE/'RANDOM_BANKS_READY.json','READY_B13_THREE_INDEPENDENT_RANDOM384_BANKS')]
        if not (BASE/f'feedback/{library}/DSW_GATE.json').exists():
            tasks.append(submit(prefix+'_'+library+'_DSW',code/'b13_frontend_feedback.py',['worker','--library',library,'--scope','DSW','--world',1],gpu=1,cpu=12,needs=guards,priority=2))
        tasks.append(submit(prefix+'_'+library+'_real16',code/'b13_frontend_feedback.py',['pool','--library',library,'--scope','real16','--world',64],gpu=16,cpu=112,needs=guards+[need(BASE/f'feedback/{library}/DSW_GATE.json','PASS_B13_FRONT_END_FEEDBACK_DSW')],priority=3))
        tasks.append(submit(prefix+'_'+library+'_real16_gate',code/'b13_frontend_feedback.py',['gate','--library',library,'--scope','real16'],cpu=16,needs=[need(BASE/f'feedback/{library}/real16/pools/00/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL')],priority=1))
        for pool in range(8):tasks.append(submit(prefix+'_'+library+f'_full{pool}',code/'b13_frontend_feedback.py',['pool','--library',library,'--pool',pool,'--world',512],gpu=16,cpu=112,needs=guards+[need(BASE/f'feedback/{library}/real16_GATE.json','PASS_B13_FRONT_END_TRUE_FEEDBACK_REAL16')],priority=5))
        tasks.append(submit(prefix+'_'+library+'_merge',code/'b13_frontend_feedback.py',['merge','--library',library,'--world',512],cpu=32,needs=[need(BASE/f'feedback/{library}/full/pools/{pool:02d}/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL') for pool in range(8)],priority=1))
        tasks.append(submit(prefix+'_'+library+'_configure',code/'b13_frontend_workflow.py',['prepare_workflow','--library',library],cpu=12,needs=[need(BASE/f'feedback/{library}/merged/COMPLETE.json','COMPLETE_B13_FRONT_END_FULL_TRUE_BEHAVIOR')],priority=1))
        cfg=ROOT/f'configs/native_core_space_v1/{library}_S20261026.json';cfg_ready=need(BASE/f'workflow/configurations/{library}/COMPLETE.json','READY_B13_FRONT_END_FRESH_WORKFLOW_CONFIGS')
        tasks.append(submit(prefix+'_'+library+'_A_DSW',code/'b13_native_core_space.py',['auxiliary_smoke','--library',library],gpu=1,cpu=12,needs=[cfg_ready],priority=2))
        tasks.append(submit(prefix+'_'+library+'_A_real16',code/'b13_v1_launch.py',['launch','--config',cfg,'--scope','real16','--steps',2],gpu=16,cpu=80,needs=[need(BASE/f'workflow/engineering/{library}/DSW_GATE.json','PASS_B13_NATIVE_CORE_FRESH_AUX_DSW')],priority=3))
        tasks.append(submit(prefix+'_'+library+'_A_gate',code/'b13_frontend_workflow.py',['auxiliary_gate','--library',library],cpu=16,needs=[need(BASE/f'workflow/runs/FRONT_{library}_S20261026/real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=1))
        predictions=[]
        for seed_value in [20261026,20261027,20261028]:
            cfg=ROOT/f'configs/native_core_space_v1/{library}_S{seed_value}.json';name=f'FRONT_{library}_S{seed_value}'
            tasks.append(submit(prefix+'_'+library+f'_S{seed_value}_A',code/'b13_v1_launch.py',['launch','--config',cfg],gpu=16,cpu=80,needs=[need(BASE/f'workflow/engineering/{library}/REAL16_GATE.json','PASS_B13_FRONT_END_FRESH_AUXILIARY_REAL16')],priority=6))
            tasks.append(submit(prefix+'_'+library+f'_S{seed_value}_prediction',code/'b13_v1_prediction.py',['pool','--config',cfg],gpu=16,cpu=80,needs=[need(BASE/f'workflow/runs/{name}/formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=7))
            predictions.append(need(BASE/f'workflow/predictions/{name}/formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
        all_predictions.extend(predictions)
        tasks.append(submit(prefix+'_'+library+'_acceptance',code/'b13_frontend_workflow.py',['accept','--library',library],cpu=32,needs=[need(BASE/f'workflow/score_packs/{library}/COMPLETE.json','COMPLETE_B13_FRONT_END_FRESH_SCORER_PACK')],priority=1))
    tasks.append(submit(prefix+'_all15_FH',code/'b13_native_core_space.py',['score_all'],gpu=15,cpu=112,needs=all_predictions,priority=8))
    tasks.append(submit(prefix+'_final_report',code/'b13_native_core_space.py',['finalize'],cpu=32,needs=[need(BASE/f'acceptance/{library}/COMPLETE.json','PASS_B13_FRONT_END_END_TO_END_LIBRARY') for library in LIBRARIES]+[need(BASE/'workflow/joint_FH_pack/COMPLETE.json','COMPLETE_B13_NATIVE_CORE_JOINT_FH_PACK')],priority=1))
    atomic(ROOT/'resources/submissions/r094_native_core_space.json',dict(time=stamp(),tasks=tasks,logical_tasks=3,new_libraries=5,new_models=15,
        highest_priority_1_to8=True,formal_native_D48_is_only_main_comparator=True,no_inflight_task_stopped=True),True)
    print('NATIVE_CORE_SPACE_HIGHEST_PRIORITY_SUBMITTED',len(tasks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare_sources','fit','random_banks','prepare_context','native_reconstruction_gate','auxiliary_smoke','dispatch','finalize','score_all']);p.add_argument('--library');p.add_argument('--stage',choices=['INNER','ALLTRAIN']);a=p.parse_args()
    {'prepare_sources':prepare_sources,'fit':lambda:fit(a.library,a.stage),'random_banks':random_banks,
     'prepare_context':prepare_context,'native_reconstruction_gate':native_reconstruction_gate,'auxiliary_smoke':lambda:auxiliary_smoke(a),
     'dispatch':dispatch,'finalize':finalize,'score_all':score_all}[a.action]()
