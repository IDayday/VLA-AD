"""K1 fitted on the exact native RL INNER/CAL/ALLTRAIN sources, never E1."""
from b13_common import *
import argparse,pickle
from b13_k1_math import Training,gaussian_ot,make_mlp

BASE=ROOT/'stage10_single_expert_control_v1'
NATIVE=ROOT/'stage3d_native_core_space_v1'
WIDTHS=[256,512];SEEDS=[2026110501,2026110502];STEPS=[2000,8000,16000]


def verify():
    check_code()
    for item in read(BASE/'SOURCE_CODE_BINDING.json')['files']:
        assert sha(item['path'])==item['sha256'],item['path']


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_bytes(pickle.dumps(value,protocol=5));os.link(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()
    return ref(path)


def sources():
    p=read(NATIVE/'SOURCE_PROTOCOL_AUDIT.json')['source_assets'];assert sha(p['path'])==p['sha256']
    return pickle.loads(Path(p['path']).read_bytes())


def coordinates(stage):
    import numpy as np
    state=sources()[stage]['state'];B=state['space']['basis'];center=state['space']['center']
    assert B.shape==(384,48)
    return state,(state['fail_view']-center)@B,(state['success_view']-center)@B


def prepare(a):
    environment('K1_native_source_preparation','v2');verify();import numpy as np
    audit=read(NATIVE/'SOURCE_PROTOCOL_AUDIT.json');assert audit['no_new_E1_fivefold_recipe']
    asset=sources();full=asset['ALLTRAIN']['state'];inner=asset['INNER']['state']
    assert len(full['Q_indices'])==1807 and len(inner['Q_indices'])==1452
    assert np.max(abs(np.asarray(full['actual_fulltoken_RMS'])-full['geometry']['teacher_rms']))<1e-12
    manifest=read(NATIVE/'FEEDBACK_CASES.json');assert len(manifest['CAL_indices'])==2021
    atomic(BASE/'CASES.json',dict(manifest,status='READY_B13_K1_NATIVE_CASES',time=stamp(),source=ref(NATIVE/'FEEDBACK_CASES.json'),
        formal_core_source=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'),native_source_audit=ref(NATIVE/'SOURCE_PROTOCOL_AUDIT.json'),
        all_pairs=1807,inner_pairs=1452,only_original_RL_v1_PDMS=True,K=1),True)
    atomic(BASE/'SOURCE_ACCEPTANCE.json',dict(status='PASS_B13_K1_NATIVE_RL_SOURCE_IDENTITY',time=stamp(),
        source=ref(NATIVE/'SOURCE_PROTOCOL_AUDIT.json'),space_full=full['space']['fit_failure_SHA'],
        actual_fulltoken_RMS=True,original_INNER_CAL_not_fivefold=True,all_pairs=1807,inner_pairs=1452,
        no_new_GT_optimization=True,primary_reference_TEST=92.40739184664649),True)


def analytic(a):
    environment('K1_analytic/'+a.stage,'v2');verify();import numpy as np,torch
    torch.set_num_threads(1);from b13_expert_fit import modules
    _,ops=modules();state,F,S=coordinates(a.stage);g=state['geometry']
    common=ops.algebra(F,S,g['coefficients'],g['L'],state['D0'],g['orders']['P_to_C']['no_direction'])
    operators={
        'mean':dict(kind='fixed',coefficients=common['mean_delta']),
        'centroid':dict(kind='fixed',coefficients=common['centroid_coefficients'])}
    for shrink in [.01,.05,.2]:operators['ot_'+str(shrink).replace('.','p')]=gaussian_ot(F,S,shrink)
    out=BASE/'fit'/a.stage/'analytic';artifact=save(out/'OPERATORS.pkl',dict(operators=operators,
        basis=state['space']['basis'],center=state['space']['center'],D0=state['D0'],view=state['view'],
        Q_indices=state['Q_indices'],source_fulltoken_RMS=state['actual_fulltoken_RMS']))
    atomic(out/'COMPLETE.json',dict(status='FITTED_B13_K1_NATIVE_ANALYTIC_OPERATORS',time=stamp(),stage=a.stage,
        pairs=len(F),artifact=artifact,operators=list(operators),same_native_D48_and_RMS=True),True)


def fit_mlp(a):
    environment('K1_fit/'+a.stage+'/'+str(a.width)+'/'+str(a.seed),'v2');verify()
    import numpy as np,torch
    torch.set_num_threads(1);from b13_expert_fit import modules
    _,ops=modules();state,F,S=coordinates(a.stage);dataset=ops.paired_rows(F,S)
    folder=BASE/f'fit/{a.stage}/MLP_W{a.width}_S{a.seed}'
    if (folder/'COMPLETE.json').exists():return
    session=Training(dataset,state['D0'],a.width,a.seed)
    targets=STEPS if a.stage=='INNER' else [a.steps]
    assert all(v in STEPS for v in targets)
    existing=[v for v in targets if (folder/f'U{v:05d}/COMPLETE.json').exists()]
    if existing:
        done=read(folder/f'U{max(existing):05d}/COMPLETE.json');snapshot=pickle.loads(Path(done['artifact']['path']).read_bytes());session.restore(snapshot)
    held=None
    if a.stage=='INNER':
        allstate=sources()['ALLTRAIN']['state'];keep=~np.isin(allstate['Q_indices'],state['Q_indices']);assert keep.sum()==355
        B=state['space']['basis'];center=state['space']['center']
        held=ops.paired_rows((allstate['fail_view'][keep]-center)@B,(allstate['success_view'][keep]-center)@B)
    curve=[];begin=time.monotonic()
    while session.completed<max(targets):
        row=session.step()
        if session.completed%500==0:
            row.update(time=stamp(),seconds=time.monotonic()-begin,train_normalized_MSE=session.error());curve.append(row)
            atomic(folder/'LIVE.json',dict(row,width=a.width,parameters=session.parameters,stage=a.stage,seed=a.seed))
        if session.completed in targets:
            step=session.completed;payload=session.snapshot();payload['curve']=curve.copy();hold_error=None
            if held is not None:
                with torch.no_grad():
                    X=torch.tensor((held['x']-session.mean)/session.scale,dtype=torch.float32)
                    Y=torch.tensor(held['y']/session.D0,dtype=torch.float32)
                    hold_error=float((session.model(X)-Y).square().mean())
            point=folder/f'U{step:05d}';artifact=save(point/'STATE.pkl',payload)
            atomic(point/'COMPLETE.json',dict(status='FITTED_B13_K1_NATIVE_GLOBAL_MLP_CHECKPOINT',time=stamp(),
                artifact=artifact,width=a.width,hidden_layers=2,parameters=session.parameters,seed=a.seed,updates=step,
                stage=a.stage,pairs=len(F),training_normalized_MSE=session.error(),held_pair_normalized_MSE=hold_error,
                held_pairs_only_diagnostic_never_in_gradient=True,original_role_weights_and_D0=True),True)
    atomic(folder/'COMPLETE.json',dict(status='FITTED_B13_K1_NATIVE_GLOBAL_MLP',time=stamp(),stage=a.stage,
        width=a.width,seed=a.seed,endpoints=targets,parameters=session.parameters,pairs=len(F),
        actual_fulltoken_D0=state['D0'],all_checkpoints_preserve_optimizer_and_generator=True),True)


def packed(a):
    verify();jobs=[];out=BASE/'fit'/a.stage/'launches';out.mkdir(parents=True,exist_ok=True)
    if a.stage=='INNER':specs=[(w,s,16000) for w in WIDTHS for s in SEEDS]
    else:
        selected=read(BASE/'CAL_SELECTION.json')['selected']
        specs=[(w,selected['mlp'+str(w)]['seed'],selected['mlp'+str(w)]['updates']) for w in WIDTHS]
    for width,seed,updates in specs:
        logfile=(out/f'W{width}_S{seed}.log').open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit_mlp','--stage',a.stage,'--width',str(width),'--seed',str(seed),'--steps',str(updates)],stdout=logfile,stderr=subprocess.STDOUT)
        jobs.append((child,logfile,width,seed))
    failures=[]
    for child,logfile,width,seed in jobs:
        rc=child.wait();logfile.close()
        if rc:failures.append(dict(width=width,seed=seed,returncode=rc))
    assert not failures,failures
    atomic(BASE/f'fit/{a.stage}/MLP_PACK.json',dict(status='FITTED_B13_K1_NATIVE_MLP_PACK',time=stamp(),stage=a.stage,models=[dict(width=w,seed=s,updates=u) for w,s,u in specs]),True)


def bank(a):
    verify();state,_,_=coordinates(a.stage)
    analytic=read(BASE/f'fit/{a.stage}/analytic/COMPLETE.json');payload=pickle.loads(Path(analytic['artifact']['path']).read_bytes())
    if a.stage=='INNER':
        for width in WIDTHS:
            for seed in SEEDS:
                for step in STEPS:
                    proof=read(BASE/f'fit/INNER/MLP_W{width}_S{seed}/U{step:05d}/COMPLETE.json')
                    payload['operators'][f'mlp{width}_S{seed}_U{step}']=pickle.loads(Path(proof['artifact']['path']).read_bytes())
    else:
        selected=read(BASE/'CAL_SELECTION.json')['selected'];payload['operators']={name:payload['operators'][name] for name in ['mean','centroid']}
        all_analytic=pickle.loads(Path(analytic['artifact']['path']).read_bytes())['operators']
        payload['operators']['ot']=all_analytic[selected['ot']['operator']]
        for width in WIDTHS:
            choice=selected['mlp'+str(width)];proof=read(BASE/f'fit/ALLTRAIN/MLP_W{width}_S{choice["seed"]}/U{choice["updates"]:05d}/COMPLETE.json')
            payload['operators']['mlp'+str(width)]=pickle.loads(Path(proof['artifact']['path']).read_bytes())
    payload['stage']=a.stage;payload['Q_indices']=state['Q_indices'];artifact=save(BASE/f'fit/{a.stage}/BANK.pkl',payload)
    atomic(BASE/f'fit/{a.stage}/BANK.json',dict(status='FROZEN_B13_K1_NATIVE_OPERATOR_MENU',time=stamp(),stage=a.stage,
        artifact=artifact,operators=list(payload['operators']),pairs=len(state['Q_indices']),
        no_TUNE_TEST_fitting=True,not_a_multi_expert_online_policy=True),True)


class Bank:
    def __init__(self,stage):
        self.payload=pickle.loads(Path(read(BASE/f'fit/{stage}/BANK.json')['artifact']['path']).read_bytes());self.models={}
        for name,operator in self.payload['operators'].items():
            if operator['kind']=='mlp':
                model=make_mlp(48,operator['width'],operator['seed']);model.load_state_dict(operator['model']);model.eval().requires_grad_(False);self.models[name]=model
    def shifts(self,mean,scope):
        import numpy as np
        from b13_k1_math import predict
        p=self.payload;B=p['basis'];x=(np.asarray(mean,np.float64)-p['center'])@B
        definitions=[dict(operator=name,dose=1.5) for name in p['operators']] if scope=='CAL' else [dict(operator=name,dose=dose) for name in p['operators'] for dose in [1.,1.5,2.]]
        out=[np.zeros(384,np.float32)]
        for spec in definitions:
            q=predict(x,p['operators'][spec['operator']],self.models.get(spec['operator']))
            shift=(2*q)@B.T;rms=float(np.sqrt(np.square(shift).mean()))
            shift*=min(1.,2*p['D0']/max(rms,1e-20));out.append((shift*spec['dose']).astype(np.float32))
        return np.stack(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','analytic','fit_mlp','packed','bank']);p.add_argument('--stage',choices=['INNER','ALLTRAIN'],default='INNER');p.add_argument('--width',type=int,choices=WIDTHS);p.add_argument('--seed',type=int);p.add_argument('--steps',type=int,default=16000);a=p.parse_args();globals()[a.action](a)
