"""Frozen native three-step mapping, matched fresh F/H, ordinary native RL core."""
from b13_common import *
import argparse

BASE=ROOT/'supplement_20261106_e2e/RL_untrained_auxiliary'
WF=BASE/'workflow'
CFG=BASE/'configs/NATIVE_UNTRAINED_A3.json'
SEEDS=[20261026,20261027,20261028]


def prepare():
    assert __import__('socket').gethostname().startswith('dsw-')
    environment('untrained_auxiliary/prepare');check_code()
    import torch
    from b13_v1_core import make_model
    main=read(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json')
    source=next(m for m in main['models'] if m['dose']=='L15' and m['seed']==20261026)['config']
    cfg=read(source['path']);assert cfg['course']=='DIRECT3' and cfg['lambda_fixed']==1.5 and cfg.get('trajectory_path')
    cfg=dict(cfg,name='RL_NATIVE_UNTRAINED_A3',workflow_root=str(WF),seed=20261026)
    torch.manual_seed(20261026);model=make_model(cfg).cpu().eval();model.set_calls(3)
    assert not model.bridge['noise'].weight.detach().count_nonzero()
    target=BASE/'INITIAL_NATIVE_BRIDGE.pt';target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists()
    torch.save(dict(bridge={k:v.detach().cpu() for k,v in model.bridge.state_dict().items()},
        untrained=True,optimizer_steps=0,initialization='same original native RL action head and zero noise adapter'),target)
    cfg.update(native_untrained_auxiliary_snapshot=ref(target),initialization='native original RL; zero learning updates',
        no_auxiliary_training=True,no_historical_learned_init=True)
    atomic(CFG,cfg,True);configs=[]
    for seed in SEEDS:
        p=BASE/'configs'/('SCORER_S'+str(seed)+'.json')
        atomic(p,dict(cfg,name='RL_UNTRAINED_A3_FH_S'+str(seed),seed=seed),True);configs.append(str(p))
    atomic(BASE/'PREPARATION.json',dict(status='PREPARED_NATIVE_UNTRAINED_A3_MATCHED_RL_CONTROL',time=stamp(),
        source_core_config=source,snapshot=ref(target),prediction_config=ref(CFG),scorer_configs=configs,
        A_training_steps=0,three_seeds_apply_to_FH_only=True,no_fake_training_epoch_receipts=True),True)
    print('UNTRAINED_AUXILIARY_CONTROL_PREPARED',flush=True)


def prediction_args(scope,world,small):
    return argparse.Namespace(config=str(CFG),scope=scope,training_scope='NOT_TRAINED',rank=0,world=world,small=small)


def smoke():
    assert __import__('socket').gethostname().startswith('dsw-')
    environment('untrained_auxiliary/DSW');import torch,numpy as np
    assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>80*(1<<30)
    import b13_v1_prediction as kernel
    a=prediction_args('DSW',1,True);kernel.rank(a);kernel.merge(a)
    d=read(WF/'predictions/RL_NATIVE_UNTRAINED_A3/DSW/COMPLETE.json')
    with np.load(d['result']['path']) as z:assert z['trajectories'].shape==(48,9,8,3) and np.isfinite(z['trajectories']).all()
    atomic(BASE/'DSW_GATE.json',dict(status='PASS_UNTRAINED_NATIVE_A3_DSW',time=stamp(),prediction=ref(WF/'predictions/RL_NATIVE_UNTRAINED_A3/DSW/COMPLETE.json'),
        actual_DSW=True,original_G_not_run_to_completion=True,auxiliary_calls=3,A_training_steps=0),True)


def real16_gate():
    check_code();import numpy as np
    parent=WF/'predictions/RL_NATIVE_UNTRAINED_A3'
    engineering=read(parent/'real16/COMPLETE.json');dsw=read(parent/'DSW/COMPLETE.json')
    ranks=[read(parent/f'real16/rank{r:02d}/COMPLETE.json') for r in range(16)]
    assert all(r['world']==16 and r['untrained_auxiliary'] and r['auxiliary_calls']==3 for r in ranks)
    assert len({r['model']['sha256'] for r in ranks})==1
    with np.load(engineering['result']['path']) as x,np.load(dsw['result']['path']) as y:
        assert np.array_equal(x['indices'],y['indices']) and len(x['indices'])==48
        error=float(abs(x['trajectories']-y['trajectories']).max());assert error<2e-4,error
    atomic(BASE/'REAL16_GATE.json',dict(status='PASS_UNTRAINED_NATIVE_A3_REAL16',time=stamp(),ranks=16,scenes=48,
        DSW_maximum_trajectory_difference=error,all_same_frozen_snapshot=True,no_A_training=True),True)


def score_pack():
    check_code();import numpy as np
    prediction=WF/'predictions/RL_NATIVE_UNTRAINED_A3/formal/COMPLETE.json';d=read(prediction)
    assert d['scenes']==115434 and not d['engineering_only']
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==3
    configs=read(BASE/'PREPARATION.json')['scorer_configs'];children=[];folder=BASE/'score_pack';folder.mkdir(parents=True,exist_ok=True)
    for device,config in zip(devices,configs):
        cfg=read(config);alias=WF/'predictions'/cfg['name']/'formal/COMPLETE.json'
        atomic(alias,dict(d,alias_of=ref(prediction),same_one_untrained_auxiliary_for_all_FH_seeds=True),True)
        log=(folder/(cfg['name']+'.log')).open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',config],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log))
    failures=[]
    for child,log in children:
        rc=child.wait();log.close()
        if rc:failures.append(rc)
    assert not failures,failures
    atomic(BASE/'SCORERS_COMPLETE.json',dict(status='COMPLETE_NATIVE_UNTRAINED_A3_MATCHED_FH',time=stamp(),models=3,
        one_training_process_per_GPU=True,no_A_training=True),True)


def report():
    check_code();import numpy as np
    from b13_report import write,table
    from b13_finalize_reports import validate_html
    assert read(BASE/'REAL16_GATE.json')['status']=='PASS_UNTRAINED_NATIVE_A3_REAL16'
    assert read(BASE/'SCORERS_COMPLETE.json')['status']=='COMPLETE_NATIVE_UNTRAINED_A3_MATCHED_FH'
    meta=read(NV/'resources/DATA.json');preparation=read(BASE/'PREPARATION.json');summary=[];models=[];test_delta=[]
    original=read(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json');cores=[m for m in original['models'] if m['dose']=='L15']
    results={p:[] for p in ['TRAIN','TUNE','TEST']};baselines={p:[] for p in results};bases={p:[] for p in results}
    for config in preparation['scorer_configs']:
        cfg=read(config);scorer=WF/'scorers'/cfg['name']/'formal';d=read(scorer/'COMPLETE.json')
        assert d['status']=='COMPLETE_B13_V1_CORE_SCORER' and not d['engineering_only']
        epoch=read(scorer/'SELECTION.json')['epoch'];assert epoch==d['main_epoch']
        curves=[read(scorer/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)]
        assert epoch==max(curves,key=lambda r:(r['PDMS'],-r['epoch']))['epoch']
        for e in range(1,5):assert read(scorer/f'epoch{e}/COMPLETE.json')['exposed']==85813
        core=next(m for m in cores if m['seed']==cfg['seed']);corecfg=read(core['config']['path'])
        corewf=Path(corecfg.get('workflow_root',ROOT/'stage1_workflow'))
        for pop in results:
            receipt=read(scorer/f'epoch{epoch}/evaluation'/pop/'COMPLETE.json')
            reference=read(corewf/'scorers'/corecfg['name']/f'formal/epoch{core["epoch"]}/evaluation'/pop/'COMPLETE.json')
            with np.load(receipt['result']['path']) as z,np.load(reference['result']['path']) as x:
                ix=z['indices'];assert np.array_equal(ix,x['indices']) and np.array_equal(ix,np.array(meta['indices'][pop]))
                assert len(ix)==len(np.unique(ix)) and np.array_equal(z['choice'],z['scores'].argmax(1))
                raw=np.load(cfg['components_path'],mmap_mode='r');truth=np.array(raw[ix,z['choice'],:,0])*100
                assert np.max(abs(truth-z['selected_per_noise']))<1e-9
                result=truth.mean(1);base=np.array(raw[ix,0,:,0]).mean(1)*100;normal=x['selected_per_noise'].mean(1)
                assert abs(result.mean()-receipt['PDMS'])<1e-9
                results[pop].append(result.copy());baselines[pop].append(normal.copy());bases[pop].append(base.copy())
        models.append([cfg['seed'],epoch,*[f'{v[-1].mean():.4f}' for v in results.values()]])
    for pop in results:
        own=np.array(results[pop]);core=np.array(baselines[pop]);base=np.array(bases[pop])
        summary.append([pop,own.shape[1],f'{own.mean():.4f}',f'{own.mean(1).std(ddof=1):.4f}',f'{core.mean():.4f}',f'{own.mean()-base.mean():+.4f}',f'{own.mean()-core.mean():+.4f}'])
    delta=(np.array(results['TEST'])-np.array(baselines['TEST'])).mean(0)
    assert abs(np.array(baselines['TEST']).mean()-92.40739184664649)<1e-9
    ids=meta['indices']['TEST'];sessions=np.array([meta['rows'][i]['session'] for i in ids]);names,inverse=np.unique(sessions,return_inverse=True)
    count=np.bincount(inverse);sums=np.bincount(inverse,weights=delta);draws=np.random.default_rng(2026110605).integers(len(names),size=(5000,len(names)))
    ci=np.quantile(sums[draws].sum(1)/count[draws].sum(1),[.025,.975]).tolist()
    behavior=[];cfg0=read(CFG);ground=np.load(cfg0['trajectory_path'],mmap_mode='r')
    initial_prediction=read(WF/'predictions/RL_NATIVE_UNTRAINED_A3/formal/COMPLETE.json')
    with np.load(initial_prediction['result']['path']) as p:
        assert np.array_equal(p['indices'],np.arange(115434));untrained=p['trajectories'].copy()
    for pop in results:
        ix=np.array(meta['indices'][pop]);target=np.array(ground[ix,:,0]);pairs=[]
        for prediction in [untrained]+[None]*3:
            if prediction is None:
                m=cores[len(pairs)-1];cfg=read(m['config']['path']);root=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'))
                d=read(root/'predictions'/cfg['name']/'formal/COMPLETE.json')
                with np.load(d['result']['path']) as z:
                    assert np.array_equal(z['indices'],np.arange(115434));value=z['trajectories'][ix]
            else:value=prediction[ix]
            diff=value-target;pos=float(np.sqrt(np.mean(diff[...,:2]**2,axis=(1,2,3))).mean())
            angle=float(abs(np.arctan2(np.sin(diff[...,2]),np.cos(diff[...,2]))).mean());pairs.append((pos,angle))
        behavior.append([pop,f'{pairs[0][0]:.4f}',f'{np.mean([x[0] for x in pairs[1:]]):.4f}',f'{pairs[0][1]:.4f}',f'{np.mean([x[1] for x in pairs[1:]]):.4f}'])
    artifact=write('supplement_rl_untrained_auxiliary.html','RL核心：三步辅助映射是否需要学习？',[
        ('完整普通结果',table(['范围','场景','不训练A3','F/H seed SD','正式训练A3','ΔBase','Δ正式核心'],summary)
            +f'<p>TEST对正式92.4074的差值{delta.mean():+.4f}，5000次会话配对区间[{ci[0]:+.4f},{ci[1]:+.4f}]。候选、原G、单前视、S0一次选择沿用五噪声均未改变。</p>'),
        ('只取消辅助映射训练','<p>从同一原生RL动作头和零噪声适配初始化，保留三步时间跨度压缩，但不执行任何A3参数更新。它仍是三次辅助动作映射，不是九条完整原G轨迹，也不是可复用的原去噪前缀。F/H对这套预测重新匹配训练，预算和主方法相同，避免直接套旧选择器造成师生失配。</p>'
            +'<p>三个种子指F/H训练；未训练A3只有一份确定的原生快照，预测严格复用，未伪造A3的训练轮次。其初始化代码和来源可复核，没有历史探索权重。</p>'),
        ('训练重复与验收',table(['F/H seed','完整TUNE选轮','TRAIN','TUNE','TEST'],models)
            +'<p>每个F/H从原生DrivoR初始化，真实TRAIN85813×4轮，六分项与真实分差监督，完整TUNE在0—4轮选模。DSW48场景与16卡结果先比对，再补115434场景，普通分数由原物理反馈逐例重算。seed均值不是集成。</p>'),
        ('是否更接近原动作行为',table(['范围','未训练位置RMSE / m','正式A3位置RMSE / m','未训练航向绝对差 / rad','正式A3航向绝对差 / rad'],behavior)
            +'<p>对同场景同S0的原G实际候选行为比较；位置先在每场景的九候选/八时间点/两个坐标取RMSE，再平均场景。正式A3为原三个模型的误差均值；航向差按圆周回绕。该误差只诊断行为近似，不把更低RMSE直接当作更高PDMS。</p>'),
        ('解释范围','<p>本项检验已选三步压缩公式下学习辅助行为映射的作用；不能推断任何可能的未经训练采样器都不好。匹配F/H的预算相同，但取消A3训练本来就减少了上游训练成本，不将它包装成等总算力的结构比较。没有新增端到端延时测量。原正式主报告和最高观察口径不改。</p>'
            +'<details><summary>证据</summary><p>配置、原生初始化快照、DSW/16卡对照、全部预测与匹配F/H位于<code>'+str(BASE)+'</code>。不引入CEM、合成样本、E1或TEST阈值调参。</p></details>')],
        finalizing=True,notice='原生正式RL／v1.1 D48／K8／λ1.5／三步核心的端到端普通消融。')
    atomic(BASE/'REPORT_DELIVERY.json',dict(status='PASS_NATIVE_UNTRAINED_A3_ORDINARY_REPORT',time=stamp(),report=artifact,
        TEST_delta=float(delta.mean()),TEST_session95CI=ci,preparation=ref(BASE/'PREPARATION.json'),DSW=ref(BASE/'DSW_GATE.json'),real16=ref(BASE/'REAL16_GATE.json'),
        scorers=ref(BASE/'SCORERS_COMPLETE.json'),ordinary_recomputed_all_three_populations=True,
        HTML_validation=validate_html(artifact['path'])),True)
    print('NATIVE_UNTRAINED_A3_REPORT_ACCEPTED',float(delta.mean()),ci,flush=True)


def dispatch():
    check_code();code=Path(__file__).parent;tasks=[];kernel=code/'b13_v1_prediction.py';control=Path(__file__).resolve()
    tasks.append(submit('b13_untrained_aux_real16',kernel,['pool','--config',CFG,'--scope','real16','--small'],gpu=16,cpu=80,
        needs=[need(BASE/'DSW_GATE.json','PASS_UNTRAINED_NATIVE_A3_DSW')],priority=510))
    tasks.append(submit('b13_untrained_aux_gate',control,['real16_gate'],cpu=16,
        needs=[need(WF/'predictions/RL_NATIVE_UNTRAINED_A3/real16/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS')],priority=500))
    tasks.append(submit('b13_untrained_aux_pred',kernel,['pool','--config',CFG],gpu=16,cpu=80,
        needs=[need(BASE/'REAL16_GATE.json','PASS_UNTRAINED_NATIVE_A3_REAL16')],priority=520))
    tasks.append(submit('b13_untrained_aux_FH',control,['score_pack'],gpu=3,cpu=48,
        needs=[need(WF/'predictions/RL_NATIVE_UNTRAINED_A3/formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS')],priority=525))
    tasks.append(submit('b13_untrained_aux_report',control,['report'],cpu=32,
        needs=[need(BASE/'SCORERS_COMPLETE.json','COMPLETE_NATIVE_UNTRAINED_A3_MATCHED_FH')],priority=500))
    atomic(ROOT/'resources/submissions/native_untrained_auxiliary_v1.json',dict(time=stamp(),tasks=tasks,
        no_A_training=True,three_matching_FH_seeds=True,all_other_planned_tasks_higher_priority=True),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','real16_gate','score_pack','report','dispatch']);a=p.parse_args();globals()[a.action]()
