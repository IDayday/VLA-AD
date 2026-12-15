"""High-priority complete-chain intervention-space controls; immutable private context."""
from b13_common import *
import argparse,pickle,shutil
BASE=ROOT/'stage3c_space_end_to_end'
OLD=ROOT/'stage3_ablations/end_to_end'
ORIENTATION=ROOT/'stage3_ablations/SPACE_ORIENTATION'
LIBRARIES=['ORIENT_R0','ORIENT_R1','ORIENT_R2','SPACE_D64','SPACE_FULL384']


def make_mlp(rank,initial_seed,device='cpu'):
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(initial_seed))
        model=torch.nn.Sequential(torch.nn.Linear(rank,96),torch.nn.Tanh(),torch.nn.Linear(96,rank))
        torch.nn.init.zeros_(model[-1].weight);torch.nn.init.zeros_(model[-1].bias)
    return model.to(device)


def prepare():
    check_code();assert not (BASE/'CODE_BUILD.json').exists()
    source_code=Path(__file__).parent;code=BASE/'code';code.mkdir(parents=True)
    for path in source_code.glob('*.py'):
        text=path.read_text()
        if path.name in ['b13_frontend_fit.py','b13_frontend_feedback.py','b13_frontend_workflow.py']:
            text=text.replace("BASE=ROOT/'stage3_ablations/end_to_end'","BASE=ROOT/'stage3c_space_end_to_end'")
        if path.name=='b13_frontend_fit.py':
            text=text.replace("if __name__=='__main__':","from b13_space_e2e import fit\n\nif __name__=='__main__':")
        if path.name=='b13_frontend_feedback.py':
            text=text.replace("fixed=a.library.startswith(('R6_','E4_'));assert", "orientation=a.library.startswith('ORIENT_R');fixed=a.library.startswith(('R6_','E4_'));assert")
            text=text.replace('if not oof and not fixed else None','if not oof and not fixed and not orientation else None')
            text=text.replace(' begin=time.monotonic();count=17 if oof else 9',' orientation_state=orientation_assets(a.library) if orientation else None\n begin=time.monotonic();count=17 if oof else 9')
            text=text.replace('targets=np.zeros((len(batch),count,8,3),np.float32);jobs=[];', 'targets=np.zeros((len(batch),count,8,3),np.float32);jobs=[];reused_indices=[];')
            text=text.replace('    if fixed:\n     deltas[j]=fixed_vectors', '''    if orientation:
     deltas[j]=orientation_delta(i,orientation_state)
     cached=orientation_state['folder']/f'formal/cases/{i:06d}/COMPLETE.json'
     if a.scope=='full' and i in orientation_state['evaluation_indices'] and cached.exists():
      prior=read(cached);assert prior['selection']==orientation_state['selection'] and prior['lambda_fixed']==1.5
      saved=np.load(prior['arrays']['path']);assert abs(saved['delta']-deltas[j]).max()<2e-5 and np.array_equal(saved['components'][0],old_truth[i,0])
      assert i not in teacher;plans[j]=saved['trajectories'];values[j]=saved['components'];reused_indices.append(i);continue
    elif fixed:
     deltas[j]=fixed_vectors''')
            # A reused case creates no new scorer job, so assignment must not
            # assume every case has a freshly submitted job.
            text=text.replace("for j,future in jobs:","for j,future in jobs:")
            text=text.replace("is_teacher=np.array([i in teacher for i in batch]))", "is_teacher=np.array([i in teacher for i in batch]))")
            text=text.replace("library=a.library,scope=a.scope", "library=a.library,scope=a.scope")
            text=text.replace('actual_recomputed_columns=columns)',"actual_recomputed_columns=columns if len(reused_indices)<len(batch) else [],reused_evaluation_indices=reused_indices)")
            text=text.replace("if __name__=='__main__':","from b13_space_e2e import Bank,orientation_assets,orientation_delta\n\nif __name__=='__main__':")
        if path.name=='b13_frontend_workflow.py':
            text=text.replace("seeds=[20261026,20261027,20261028] if a.library.startswith(('E1_','R6_')) else [20261026]","seeds=[20261026,20261027,20261028]")
            text=text.replace('configs/frontend_end_to_end/','configs/space_end_to_end/')
        compile(text,str(code/path.name),'exec');(code/path.name).write_text(text)
    (code/'PLAN_SNAPSHOT.md').write_text((ROOT/'PLAN.md').read_text())
    pairs=read(OLD/'PAIRS.json');atomic(BASE/'PAIRS.json',dict(pairs,exact_verified_source=ref(OLD/'PAIRS.json')),True)
    manifest=read(OLD/'FEEDBACK_CASES.json');atomic(BASE/'FEEDBACK_CASES.json',dict(manifest,source_matched_control=ref(OLD/'FEEDBACK_CASES.json')),True)
    atomic(BASE/'LIBRARIES.json',dict(status='PLANNED_B13_SPACE_COMPLETE_CHAIN_CONTROLS',time=stamp(),libraries=LIBRARIES,rank={'SPACE_D64':64,'SPACE_FULL384':384},random_construction_seeds=read(ORIENTATION/'CASES.json')['seeds'],training_seeds=[20261026,20261027,20261028],fixed_MLP_hidden=96,MLP_updates=2000,reference_orientation=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'),reference_dimension=ref(OLD/'acceptance/E1_DIRECTION_MATCHED/COMPLETE.json'),not_the_same_reference_library=True),True)
    atomic(BASE/'CODE_BUILD.json',dict(status='BUILT_B13_IMMUTABLE_SPACE_CONTROL_CONTEXT',time=stamp(),files={p.name:sha(p) for p in code.glob('*.py')},source_code=str(source_code)),True)
    print('SPACE_CONTEXT_PREPARED',code,flush=True)


def fit(a):
    environment(f'space_E2E_fit/{a.library}/{a.fold}','v2');check_code();import numpy as np,torch
    from b13_expert_fit import modules
    torch.set_num_threads(1);geo,ops=modules();ops.old.make_mlp=make_mlp
    assert a.library in ['SPACE_D64','SPACE_FULL384'];rank=64 if a.library=='SPACE_D64' else 384
    pack=read(BASE/'PAIRS.json');arrays=np.load(pack['artifact']['path']);rows=pack['rows'];take=np.array([i for i,r in enumerate(rows) if a.fold<0 or pack['folds'][r['session']]!=a.fold]);held=np.array([i for i,r in enumerate(rows) if a.fold>=0 and pack['folds'][r['session']]==a.fold]);F=arrays['base'][take];S=arrays['teacher'][take];delta=S-F;rms=np.sqrt(np.square(delta).mean(1));D0=float(np.median(rms))
    original=read(OLD/f'libraries/E1_DIRECTION_MATCHED/fold{a.fold}/COMPLETE.json');reference=pickle.loads(Path(original['artifact']['path']).read_bytes());assert np.array_equal(reference['fit_indices'],take) and abs(reference['D0']-D0)<1e-14
    cluster=reference['cluster'];labels=cluster['labels'];assert np.array_equal(reference['held_indices'],held)
    if rank==64:
        space=geo.fit_space(F,S,rms,'D','valid_shared384',64);assert space['status']=='VALID_SPACE';B=space['basis'];assert abs(B[:,:48]-reference['basis']).max()<1e-10
    else:
        B=np.eye(384,dtype=np.float64);space=dict(status='FULL_IDENTITY_NO_PROJECTION',basis=B,center=np.zeros(384),rank=384,SVD_fitted=False)
    experts=[]
    for k in range(8):
        ix=np.flatnonzero(labels==k);f=F[ix]@B;s=S[ix]@B;d=s-f;unit=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12);center=unit.mean(0);centroid=center/max(float(np.linalg.norm(center)),1e-12)*D0*np.sqrt(384.)
        training=ops.MLPTrainingSession(ops.paired_rows(f,s),D0,20261113+k,'cpu');training.recipe['hidden']=96;curve=[]
        for step in range(2000):
            value=training.step()
            if step%200==0:curve.append({key:v for key,v in value.items() if key!='batch_indices'})
        experts.append(dict(cluster=k,centroid_D0=centroid,MLP=training.snapshot(),fit_source_indices=take[ix],teacher_source_indices=take[ix],sessions=sorted({rows[take[j]]['session'] for j in ix}),curve=curve))
    payload=dict(basis=B,center=space['center'],space=space,cluster=cluster,D0=D0,experts=experts,fit_indices=take,held_indices=held,folds=pack['folds'],view=dict(view='valid_shared384'),fixed_hidden=96)
    out=BASE/'libraries'/a.library/f'fold{a.fold}';out.mkdir(parents=True,exist_ok=True);destination=out/'PROPOSALS.pkl'
    diagnostics=fitting_diagnostics(payload,arrays,out)
    with destination.open('xb') as f:pickle.dump(payload,f,protocol=pickle.HIGHEST_PROTOCOL)
    atomic(out/'COMPLETE.json',dict(status='FITTED_B13_FRONT_END_CONTROL_PROPOSALS',time=stamp(),library=a.library,fold=a.fold,rank=rank,K=8,fit_pairs=len(take),held_pairs=len(held),artifact=ref(destination),source_pairs=ref(BASE/'PAIRS.json'),cluster_reused_exact_same_full384_direction_fit=ref(OLD/f'libraries/E1_DIRECTION_MATCHED/fold{a.fold}/COMPLETE.json'),cluster_not_projected_before_clustering=True,menu=['centroid_D0','mlp'],MLP_hidden=96,MLP_updates=2000,no_projection=rank==384,D0=D0,fitting_generalization=diagnostics),True)


def fitting_diagnostics(payload,arrays,out):
    import numpy as np,torch
    B=payload['basis'];rank=B.shape[1];models=[]
    for expert in payload['experts']:
        saved=expert['MLP'];model=make_mlp(rank,saved['seed']);model.load_state_dict(saved['model']);model.eval().requires_grad_(False);models.append(model)
    rows=[];saved_arrays={}
    for split,key in [('fit','fit_indices'),('held_session','held_indices')]:
        ids=payload[key]
        if not len(ids):continue
        f=arrays['base'][ids];s=arrays['teacher'][ids];delta=s-f;owner=payload['cluster']['labels'] if split=='fit' else np.argmax((delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-12))@payload['cluster']['centers'].T,axis=1)
        for method in ['centroid_D0','mlp']:
            failure=np.zeros(len(ids));success=np.zeros(len(ids))
            for k,expert in enumerate(payload['experts']):
                take=np.flatnonzero(owner==k)
                if not len(take):continue
                if method=='centroid_D0':q=np.broadcast_to(expert['centroid_D0'],(len(take),rank));qs=q
                else:
                    snapshot=expert['MLP']
                    def predict(x):
                        value=torch.from_numpy(((x@B-snapshot['mean'])/snapshot['scale']).astype(np.float32))
                        with torch.no_grad():return models[k](value).numpy().astype(np.float64)*snapshot['D0']
                    q=predict(f[take]);qs=predict(s[take])
                failure[take]=np.sqrt(np.square(q@B.T-delta[take]).mean(1));success[take]=np.sqrt(np.square(qs@B.T).mean(1))
            rows.append(dict(split=split,method=method,pairs=len(ids),failure_prediction_physical384_RMS=float(failure.mean()),optimized_success_fixed_point_physical384_RMS=float(success.mean())))
            saved_arrays[split+'_'+method+'_failure_RMS']=failure;saved_arrays[split+'_'+method+'_success_RMS']=success
        saved_arrays[split+'_indices']=ids
    artifact=npz(out/'FIT_GENERALIZATION.npz',**saved_arrays)
    return dict(rows=rows,artifact=artifact,common_physical_dimension=384,raw_operator_before_alpha_and_clipping=True,held_owner_uses_privileged_paired_direction_for_diagnosis_only=True,feature_error_not_a_behavior_score=True)


def baseline_diagnostics():
    environment('space_E2E_matched_D48_diagnostics','v2');check_code();import numpy as np
    arrays=np.load(read(BASE/'PAIRS.json')['artifact']['path']);rows=[]
    for fold in [-1,0,1,2,3,4]:
        path=OLD/f'libraries/E1_DIRECTION_MATCHED/fold{fold}/COMPLETE.json';proof=read(path);payload=pickle.loads(Path(proof['artifact']['path']).read_bytes());out=BASE/f'reference_D48/fold{fold}';out.mkdir(parents=True,exist_ok=True);d=fitting_diagnostics(payload,arrays,out);rows.append(dict(fold=fold,source=ref(path),diagnostics=d))
    atomic(BASE/'reference_D48/COMPLETE.json',dict(status='PASS_B13_MATCHED_D48_READONLY_GENERALIZATION_DIAGNOSTICS',time=stamp(),folds=rows,no_refitting_or_retraining=True),True)


class Bank:
    def __init__(self,library,fold):
        self.payload=pickle.loads(Path(read(BASE/'libraries'/library/f'fold{fold}/COMPLETE.json')['artifact']['path']).read_bytes());rank=self.payload['basis'].shape[1];self.models=[]
        for expert in self.payload['experts']:
            saved=expert['MLP'];model=make_mlp(rank,saved['seed']);model.load_state_dict(saved['model']);model.eval().requires_grad_(False);self.models.append(model)

    def shifts(self,mean,dose=1.5):
        import numpy as np,torch
        p=self.payload;B=p['basis'];D0=p['D0'];x=mean.astype(np.float64)@B;out=[np.zeros(384,np.float32)]
        for method in ['centroid_D0','mlp']:
            for j,expert in enumerate(p['experts']):
                q=expert['centroid_D0']
                if method=='mlp':
                    saved=expert['MLP'];value=torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
                    with torch.no_grad():q=self.models[j](value)[0].numpy().astype(np.float64)*saved['D0']
                delta=(2*q)@B.T;rms=np.sqrt(np.square(delta).mean());delta*=min(1.,2*D0/max(float(rms),1e-20));out.append((dose*delta).astype(np.float32))
        return np.stack(out)


def orientation_assets(library):
    import numpy as np,torch
    rotation=int(library[-1]);manifest=read(ORIENTATION/'CASES.json');basis=np.load(manifest['bases']['path'])
    return dict(original=torch.tensor(basis['original'],device='cuda',dtype=torch.float32),random=torch.tensor(basis['random'][rotation],device='cuda',dtype=torch.float32),unit_delta=np.load(W/'1027-route_information_diagnosis_batch7/stage3/cache/states_v1/DELTAS384.npy',mmap_mode='r'),folder=ORIENTATION/f'R{rotation}',selection=manifest['selection'],evaluation_indices=set(manifest['indices']))


def orientation_delta(index,state):
    import torch
    from b13_space_orientation import rotate
    value=torch.tensor(state['unit_delta'][index][None],device='cuda')*1.5
    return rotate(value,state['original'],state['random'])[0].cpu().numpy()


def math_gate():
    environment('space_E2E_math_DSW');check_code();import torch,numpy as np
    from b13_expert_fit import modules
    torch.set_num_threads(1);_,ops=modules();original=ops.old.make_mlp;ops.old.make_mlp=make_mlp;records=[]
    for rank in [48,64,384]:
        a=make_mlp(rank,20261113);b=original(rank,20261113)
        if rank==48:assert all(torch.equal(a.state_dict()[k],v) for k,v in b.state_dict().items())
        data=np.random.default_rng(13).normal(size=(96,rank));target=data+np.random.default_rng(17).normal(size=data.shape)*.01
        session=ops.MLPTrainingSession(ops.paired_rows(data,target),.02,20261113);session.recipe['hidden']=96
        for _ in range(3):r=session.step()
        assert r['loss']>=0 and np.isfinite(r['gradient_norm_before_clip']);records.append(dict(rank=rank,MLP_hidden=96,loss=r['loss'],parameters=sum(p.numel() for p in session.model.parameters())))
    ops.old.make_mlp=original
    atomic(BASE/'MATH_GATE.json',dict(status='PASS_B13_SPACE_MATH_DSW',time=stamp(),records=records,D48_initialization_matches_old_E1_exactly=True,no_real_outcomes_used=True),True)


def auxiliary_smoke(a):
    environment('space_aux_DSW/'+a.library);check_code();import torch
    from b13_v1_core import Data,make_model
    cfg=read(ROOT/f'configs/space_end_to_end/{a.library}_S20261026.json');torch.set_num_threads(1);data=Data(cfg);model=make_model(cfg).cuda();e={k:v.cuda() for k,v in data.batch(data.ids[:2]).items()};before=model.frozen_hash();out=model(e);loss=16*(out['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward();grad=torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True);assert grad>0 and torch.isfinite(loss) and model.frozen_hash()==before
    atomic(BASE/'workflow/engineering'/a.library/'DSW_GATE.json',dict(status='PASS_B13_SPACE_FRESH_AUX_DSW',time=stamp(),loss=float(loss),gradient=float(grad),K=8,original_G_frozen=True),True)


def dispatch():
    check_code();code=Path(__file__).parent;tasks=[];prefix='b13_r091_space_E2E';ready=[need(BASE/'MATH_GATE.json','PASS_B13_SPACE_MATH_DSW')]
    tasks.append(submit(prefix+'_matched_D48_diagnostics',code/'b13_space_e2e.py',['baseline_diagnostics'],cpu=16,needs=ready,priority=10))
    for library in LIBRARIES:
        guards=list(ready)
        if not library.startswith('ORIENT_'):
            tasks.append(submit(prefix+'_'+library+'_fit',code/'b13_frontend_workflow.py',['fit_pack','--library',library],cpu=40,needs=guards,priority=10));guards+=[need(BASE/'libraries'/library/'COMPLETE.json','FITTED_B13_FRONT_END_SIX_FOLD_PROPOSALS')]
            tasks.append(submit(prefix+'_'+library+'_OOF_DSW',code/'b13_frontend_feedback.py',['worker','--library',library,'--scope','DSW_OOF','--world',1],gpu=1,cpu=8,needs=guards,priority=11))
            tasks.append(submit(prefix+'_'+library+'_OOF_real16',code/'b13_frontend_feedback.py',['pool','--library',library,'--scope','real16OOF','--world',64],gpu=16,cpu=112,needs=guards+[need(BASE/'feedback'/library/'DSW_OOF_GATE.json','PASS_B13_FRONT_END_FEEDBACK_DSW')],priority=12))
            tasks.append(submit(prefix+'_'+library+'_OOF_gate',code/'b13_frontend_feedback.py',['gate','--library',library,'--scope','real16OOF'],cpu=16,needs=[need(BASE/'feedback'/library/'real16OOF/pools/00/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL')],priority=10))
            for pool in range(2):tasks.append(submit(prefix+'_'+library+f'_OOF{pool}',code/'b13_frontend_feedback.py',['pool','--library',library,'--scope','OOF','--pool',pool,'--world',128],gpu=16,cpu=112,needs=[need(BASE/'feedback'/library/'real16OOF_GATE.json','PASS_B13_FRONT_END_TRUE_FEEDBACK_REAL16')],priority=13))
            tasks.append(submit(prefix+'_'+library+'_select',code/'b13_frontend_feedback.py',['select','--library',library,'--world',128],cpu=24,needs=[need(BASE/'feedback'/library/f'OOF/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL') for q in range(2)],priority=10));guards+=[need(BASE/'feedback'/library/'BANK_SELECTION.json','FROZEN_B13_FRONT_END_OPERATOR_BANK')]
        if not (BASE/'feedback'/library/'DSW_GATE.json').exists():tasks.append(submit(prefix+'_'+library+'_DSW',code/'b13_frontend_feedback.py',['worker','--library',library,'--scope','DSW','--world',1],gpu=1,cpu=8,needs=guards,priority=11))
        tasks.append(submit(prefix+'_'+library+'_real16',code/'b13_frontend_feedback.py',['pool','--library',library,'--scope','real16','--world',64],gpu=16,cpu=112,needs=guards+[need(BASE/'feedback'/library/'DSW_GATE.json','PASS_B13_FRONT_END_FEEDBACK_DSW')],priority=12))
        tasks.append(submit(prefix+'_'+library+'_real16_gate',code/'b13_frontend_feedback.py',['gate','--library',library,'--scope','real16'],cpu=16,needs=[need(BASE/'feedback'/library/'real16/pools/00/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL')],priority=10))
        for pool in range(8):tasks.append(submit(prefix+'_'+library+f'_full{pool}',code/'b13_frontend_feedback.py',['pool','--library',library,'--pool',pool,'--world',512],gpu=16,cpu=112,needs=guards+[need(BASE/'feedback'/library/'real16_GATE.json','PASS_B13_FRONT_END_TRUE_FEEDBACK_REAL16')],priority=14))
        tasks.append(submit(prefix+'_'+library+'_merge',code/'b13_frontend_feedback.py',['merge','--library',library,'--world',512],cpu=32,needs=[need(BASE/'feedback'/library/f'full/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL') for q in range(8)],priority=10))
        tasks.append(submit(prefix+'_'+library+'_configure',code/'b13_frontend_workflow.py',['prepare_workflow','--library',library],cpu=8,needs=[need(BASE/'feedback'/library/'merged/COMPLETE.json','COMPLETE_B13_FRONT_END_FULL_TRUE_BEHAVIOR')],priority=10))
        path=ROOT/f'configs/space_end_to_end/{library}_S20261026.json';cfgready=need(BASE/'workflow/configurations'/library/'COMPLETE.json','READY_B13_FRONT_END_FRESH_WORKFLOW_CONFIGS')
        tasks.append(submit(prefix+'_'+library+'_A_DSW',code/'b13_space_e2e.py',['auxiliary_smoke','--library',library],gpu=1,cpu=12,needs=[cfgready],priority=11))
        tasks.append(submit(prefix+'_'+library+'_A_real16',code/'b13_v1_launch.py',['launch','--config',path,'--scope','real16','--steps',2],gpu=16,cpu=80,needs=[need(BASE/'workflow/engineering'/library/'DSW_GATE.json','PASS_B13_SPACE_FRESH_AUX_DSW')],priority=12))
        tasks.append(submit(prefix+'_'+library+'_A_gate',code/'b13_frontend_workflow.py',['auxiliary_gate','--library',library],cpu=16,needs=[need(BASE/'workflow/runs'/f'FRONT_{library}_S20261026'/'real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=10));pred=[]
        for seed in [20261026,20261027,20261028]:
            path=ROOT/f'configs/space_end_to_end/{library}_S{seed}.json';name=f'FRONT_{library}_S{seed}'
            tasks.append(submit(prefix+'_'+library+f'_S{seed}_A',code/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,needs=[need(BASE/'workflow/engineering'/library/'REAL16_GATE.json','PASS_B13_FRONT_END_FRESH_AUXILIARY_REAL16')],priority=15));tasks.append(submit(prefix+'_'+library+f'_S{seed}_prediction',code/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,needs=[need(BASE/'workflow/runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=16));pred.append(need(BASE/'workflow/predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
        tasks.append(submit(prefix+'_'+library+'_FH',code/'b13_frontend_workflow.py',['score_pack','--library',library],gpu=3,cpu=32,needs=pred,priority=17));tasks.append(submit(prefix+'_'+library+'_acceptance',code/'b13_frontend_workflow.py',['accept','--library',library],cpu=32,needs=[need(BASE/'workflow/score_packs'/library/'COMPLETE.json','COMPLETE_B13_FRONT_END_FRESH_SCORER_PACK')],priority=10))
    tasks.append(submit(prefix+'_final_report',code/'b13_space_e2e.py',['finalize'],cpu=32,needs=[need(BASE/'acceptance'/library/'COMPLETE.json','PASS_B13_FRONT_END_END_TO_END_LIBRARY') for library in LIBRARIES]+[need(BASE/'reference_D48/COMPLETE.json','PASS_B13_MATCHED_D48_READONLY_GENERALIZATION_DIAGNOSTICS')],priority=10))
    atomic(ROOT/'resources/submissions/r091_space_E2E.json',dict(time=stamp(),tasks=tasks,highest_priority_10_to17=True,logical_experiments=3,random_libraries=3,total_new_models=15,old_current_computations_not_stopped=True,source=ref(BASE/'CODE_BUILD.json')),True)
    print('SPACE_E2E_HIGHEST_PRIORITY_SUBMITTED',len(tasks),flush=True)


def finalize():
    check_code();import numpy as np
    from b13_report import write,table,e
    meta=read(NV/'resources/DATA.json');libraries=[];all_selected={};base_values={};population_names=['TRAIN','TUNE','TEST']
    def selected(cfg,pop):
        wf=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'));run=wf/'scorers'/cfg['name']/'formal';done=read(run/'COMPLETE.json');epoch=done['main_epoch'];curves=[read(run/f'epoch{n}/evaluation/TUNE/COMPLETE.json') for n in range(5)];assert epoch==max(curves,key=lambda r:(r['PDMS'],-r['epoch']))['epoch'];p=run/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json';row=read(p);z=np.load(row['result']['path']);assert np.array_equal(z['indices'],np.array(meta['indices'][pop]));assert np.array_equal(z['choice'],z['scores'].argmax(1));return z['selected_per_noise'].mean(1),row,z['choice']
    for library in LIBRARIES:
        receipt=BASE/'acceptance'/library/'COMPLETE.json';d=read(receipt);assert len(d['models'])==3;feedback=read(BASE/'feedback'/library/'merged/COMPLETE.json');truth=np.load(feedback['components_path'],mmap_mode='r');policies={p:[] for p in population_names};summary={}
        for model in d['models']:
            cfg=read(model['config']['path']);wf=Path(cfg['workflow_root']);assert cfg['K']==8 and cfg['lambda_fixed']==1.5 and cfg['no_CEM'] and cfg['no_synthetic']
            for ep in range(1,5):
                p=wf/'runs'/cfg['name']/f'formal/epoch{ep}';trained=read(p/'COMPLETE.json');assert trained['exposed']==32768 and trained['calls']==3 and any(t['gradient']>0 for t in trained['trace']);ranks=[read(p/f'rank{r:02d}_FINAL.json') for r in range(16)];assert len({r['weights_sha256'] for r in ranks})==1
                trained=read(wf/'scorers'/cfg['name']/f'formal/epoch{ep}/COMPLETE.json');assert trained['exposed']==85813 and any(t['gradient']>0 for t in trained['trace'])
            for pop in population_names:
                values,row,choice=selected(cfg,pop);ids=np.array(meta['indices'][pop]);actual=np.array(truth[ids,choice,:,0]).mean(1)*100;assert abs(values-actual).max()<1e-10 and abs(actual.mean()-row['PDMS'])<1e-10;policies[pop].append(values);base_values[pop]=np.array(truth[ids,0,:,0]).mean(1)*100
        for pop in population_names:
            actual=np.stack(policies[pop]);ids=np.array(meta['indices'][pop]);scores=actual.mean(1);oracle=np.array(truth[ids,...,0]).mean(2).max(1)*100
            summary[pop]=dict(mean=float(scores.mean()),training_seed_SD=float(scores.std(ddof=1)),Base=float(base_values[pop].mean()),delta=float(scores.mean()-base_values[pop].mean()),Oracle=float(oracle.mean()))
        all_selected[library]=policies;libraries.append(dict(library=library,statistics=summary,acceptance=ref(receipt)))
    references={}
    for name,paths in [('native_D48',[ROOT/f'configs/strength/L15_S{s}.json' for s in [20261026,20261027,20261028]]),('matched_D48',[Path(m['config']['path']) for m in read(OLD/'acceptance/E1_DIRECTION_MATCHED/COMPLETE.json')['models']])]:
        references[name]={pop:np.stack([selected(read(path),pop)[0] for path in paths]).mean(0) for pop in population_names}
    comparisons=[];ids=meta['indices']['TEST'];sessions=np.array([meta['rows'][i]['session'] for i in ids]);unique=sorted(set(sessions));rng=np.random.default_rng(2026110491)
    for name,refname in [('AMBIENT_RANDOM','native_D48'),('SPACE_D64','matched_D48'),('SPACE_FULL384','matched_D48')]:
        keys=['ORIENT_R0','ORIENT_R1','ORIENT_R2'] if name=='AMBIENT_RANDOM' else [name]
        candidate=np.stack([np.stack(all_selected[key]['TEST']).mean(0) for key in keys]).mean(0);difference=references[refname]['TEST']-candidate;sums=np.array([difference[sessions==s].sum() for s in unique]);counts=np.array([(sessions==s).sum() for s in unique]);draw=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=4000);boot=(draw@sums)/(draw@counts)
        comparisons.append(dict(control=name,reference=refname,reference_minus_control=float(difference.mean()),session_bootstrap95CI=np.quantile(boot,[.025,.975]).tolist(),conditional_on_fixed_trained_policies=True))
    rows=[[item['library'],*[f"{item['statistics'][p]['mean']:.4f}" for p in population_names],f"{item['statistics']['TEST']['training_seed_SD']:.4f}",f"{item['statistics']['TEST']['Oracle']:.4f}",f"{item['statistics']['TEST']['delta']:+.4f}"] for item in libraries]
    capacity_rows=[[item['library'],pop,f"{r['Oracle']:.4f}",f"{r['mean']:.4f}",f"{r['Oracle']-r['mean']:.4f}",f"{r['delta']:+.4f}"] for item in libraries for pop,r in item['statistics'].items()]
    fitting_rows=[];OOF_rows=[]
    for dimension,library in [(48,'E1_DIRECTION_MATCHED'),(64,'SPACE_D64'),(384,'SPACE_FULL384')]:
        if dimension==48:
            fits=read(BASE/'reference_D48/COMPLETE.json')['folds'];diags={r['fold']:r['diagnostics'] for r in fits};feedback_root=OLD/'feedback'/library
        else:
            diags={f:read(BASE/'libraries'/library/f'fold{f}/COMPLETE.json')['fitting_generalization'] for f in [-1,0,1,2,3,4]};feedback_root=BASE/'feedback'/library
        bank=read(feedback_root/'BANK_SELECTION.json');response=np.load(bank['source']['path']);columns=[0]+[1+k+8*int(family=='mlp') for k,family in enumerate(bank['families'])];matrix=response['PDMS'];weights=response['weights'];gain=float(((matrix[:,columns].max(1)-matrix[:,0])*weights).sum());assert abs(gain-bank['weighted_TRAIN_OOF_Oracle_gain'])<1e-10
        OOF_rows.append([dimension,f'{gain:+.4f}',len(response['indices']),'／'.join(bank['families'])])
        for method in ['centroid_D0','mlp']:
            full=next(r for r in diags[-1]['rows'] if r['split']=='fit' and r['method']==method);held=[r for f in range(5) for r in diags[f]['rows'] if r['split']=='held_session' and r['method']==method];N=sum(r['pairs'] for r in held)
            mean=lambda key:sum(r[key]*r['pairs'] for r in held)/N
            fitting_rows.append([dimension,method,full['pairs'],f"{full['failure_prediction_physical384_RMS']:.6f}",f"{mean('failure_prediction_physical384_RMS'):.6f}",f"{full['optimized_success_fixed_point_physical384_RMS']:.6f}",f"{mean('optimized_success_fixed_point_physical384_RMS'):.6f}",bank['families'].count(method)])
    refrows=[[name,*[f'{v[pop].mean():.4f}' for pop in population_names]] for name,v in references.items()]
    sections=[('研究问题与固定条件','<p>补齐空间对照的端到端证据：各库都用自身真实候选反馈，从原G和原生DrivoR重新训练三步辅助与单前视选择器。K8、力度1.5、数据划分、32768教师和四轮预算、85813评分训练和四轮预算、完整TUNE选模及固定修法S0—S4评价均保持。</p>'),('完整自然人口结果',table(['专家库','TRAIN三seed均值','TUNE三seed均值','TEST三seed均值','TEST seed SD','TEST Oracle','TEST ΔBase'],rows)+'<p>三个随机朝向均保留，每个朝向三个独立训练模型；表内三seed均值不是在线集成。Oracle与普通选择不同，不能只凭候选库上限代替普通收益。</p>'),('训练能力与留出泛化',table(['专家库','人口','Oracle','普通三seed均值','选择损失','普通ΔBase'],capacity_rows)+'<p>TRAIN是训练回测，TUNE参与选模，TEST是留出观察。相同配对下，全维可能训练侧更好却泛化较差，也可能同时改善留出表现；必须对照两端，不能只看TEST或特征拟合误差。配对特征误差按共同384维物理RMS记录，另有会话留出实际OOF行为矩阵。</p>'),('两个匹配参照',table(['参照','TRAIN','TUNE','TEST'],refrows)+'<p>随机朝向保留原生专家的修复坐标、条件化及逐场景RMS，因此与原生D48主库比较。D64／全维重拟合使用E1的共同配对、全384方向聚类、pooled RMS定标、centroid／MLP菜单和2000更新，因此与已完成的匹配D48比较；不能把匹配D48与原生主库混为一个方案。MLP隐藏宽度三维度均固定96，输入输出参数随维度变化。</p>'),('配对会话差与解释边界',table(['控制','匹配参照','参照−控制 PDMS','44会话描述性95%区间'],[[c['control'],c['reference'],f"{c['reference_minus_control']:+.4f}",f"[{c['session_bootstrap95CI'][0]:+.4f}, {c['session_bootstrap95CI'][1]:+.4f}]"] for c in comparisons])+'<p>随机朝向在384维中随机采正交基，不是在有效D48内部随机；保留旧坐标并不等同于重新拟合最优随机空间算子。该对照检验有效干预朝向，不证明GT配对是唯一正确方法。FULL384直接使用恒等映射，没有进行384维SVD。全维若较差，结论限于当前固定隐藏容量、预算与算子族，不能否定所有全维修复。</p><p>会话区间固定这些已训练政策，不包含训练随机性、未校正多重比较；TEST已被历史研究反复观察，不称新盲测。</p>'),('来源与复核','<details><summary>展开冻结实现、结果和反馈来源</summary><p><code>'+e(BASE/'CODE_BUILD.json')+'</code></p>'+''.join('<p><code>'+e(item['acceptance']['path'])+'</code></p>' for item in libraries)+'<p>旧随机方向TUNE／TEST反馈在逐场景核验基、力度、原G、噪声和delta一致后复用，训练侧真实反馈补齐；无旧选择器权重复用。</p></details>')]
    sections.insert(3,('配对拟合与会话留出诊断','<details><summary>共同384维物理RMS、会话留出行为与算子入选</summary>'+table(['维度','方法','配对数','全拟合失败RMS','会话留出失败RMS','全拟合优化成功固定点RMS','留出固定点RMS','最终入选数'],fitting_rows)+table(['维度','TRAIN会话留出Oracle增益估计','反馈场景数','最终八算子'],OOF_rows)+'<p>失败／成功均指GT优化配对状态，成功固定点不是自然高分场景保持。误差在共同384维中计算，且在α和限幅前统计；不以不同坐标数的平均MSE比较。会话留出簇归属使用配对方向，仅用于特权诊断。特征拟合改善不保证实际PDMS，最终以完整普通与Oracle评价为准。</p></details>'))
    artifact=write('stage3c_space_end_to_end.html','干预空间消融：随机朝向、D64与全维修复',sections,finalizing=True,notice='三项空间消融、五个独立库与15个普通模型均已完成完整评价和独立数组复算。')
    atomic(BASE/'FINAL_ACCEPTANCE.json',dict(status='PASS_B13_AMBIENT_RANDOM_D64_FULL384_COMPLETE_CHAIN',time=stamp(),libraries=libraries,comparisons=comparisons,references={name:{pop:float(v[pop].mean()) for pop in population_names} for name,v in references.items()},fitting_generalization_rows=fitting_rows,OOF_behavior_rows=OOF_rows,models=15,full_TRAIN_TUNE_TEST=True,report=artifact),True)
    print('SPACE_CONTROLS_COMPLETE_CHAIN_ACCEPTED',artifact,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','fit','math_gate','auxiliary_smoke','dispatch','finalize','baseline_diagnostics']);parser.add_argument('--library');parser.add_argument('--fold',type=int,default=-1);args=parser.parse_args()
    {'prepare':prepare,'fit':lambda:fit(args),'math_gate':math_gate,'auxiliary_smoke':lambda:auxiliary_smoke(args),'dispatch':dispatch,'finalize':finalize,'baseline_diagnostics':baseline_diagnostics}[args.action]()
