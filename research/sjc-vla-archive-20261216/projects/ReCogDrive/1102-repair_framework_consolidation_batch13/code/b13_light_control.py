"""One planned selector-side control, matched native K8/1.5 feedback and exposure."""
from b13_common import *
import argparse
BASE=ROOT/'stage3_selector_control'


def prepare():
    if (BASE/'CONFIGS.json').exists():
        assert read(BASE/'CONFIGS.json')['status']=='READY_B13_MATCHED_LIGHT_READOUT_CONTROL'
        return
    check_code();main=read(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json');template=read(main['representative']['config']['path']);configs=[]
    for s in [20261026,20261027,20261028]:
        path=ROOT/f'configs/selector_control/LIGHT_S{s}.json'
        cfg=dict(template,name=f'LIGHT_READOUT_S{s}',seed=s,auxiliary_kind='TOKEN_READOUT',course='LIGHT_READOUT',workflow_root=str(BASE/'workflow'),learning_rate=1e-4,light_blocks=2,light_width=256,light_queries=8,light_initialization='fresh random seed; no historical encoder',light_native_DiT_calls=0,comparison_source=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'))
        atomic(path,cfg,True);configs.append(str(path))
    atomic(BASE/'CONFIGS.json',dict(status='READY_B13_MATCHED_LIGHT_READOUT_CONTROL',time=stamp(),configs=configs,source_method=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'),same_native_K8_L15_feedback=True,same_teacher32768_four_epochs=True,same_FH_full_TRAIN_four_epochs=True,light_learning_rate=1e-4,native_auxiliary_learning_rate=1e-5,comparison='whole lightweight-readout vs native-prior A3 route, not a pure count-of-calls causal ablation'),True)


def smoke():
    if (BASE/'DSW_GATE.json').exists():
        assert read(BASE/'DSW_GATE.json')['status']=='PASS_B13_LIGHT_READOUT_DSW'
        return
    environment('light_control_DSW');check_code();import torch
    from b13_v1_core import Data,make_model
    cfg=read(read(BASE/'CONFIGS.json')['configs'][0]);torch.manual_seed(cfg['seed']);torch.set_num_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    data=Data(cfg);model=make_model(cfg).cuda();e={k:v.cuda() for k,v in data.batch(data.ids[:2]).items()}
    out=model(e);assert out['trajectory'].shape==(2,9,8,3) and model.calls==0
    loss=16*(out['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);assert torch.isfinite(loss) and grad>0
    atomic(BASE/'DSW_GATE.json',dict(status='PASS_B13_LIGHT_READOUT_DSW',time=stamp(),device=torch.cuda.get_device_name(0),loss=float(loss),gradient=float(grad),native_DiT_calls=0,train_parameters=sum(p.numel() for p in model.parameters()),no_frozen_G_weights_loaded=True),True)


def gate():
    check_code();cfg=read(read(BASE/'CONFIGS.json')['configs'][0]);run=BASE/'workflow/runs'/cfg['name']/'real16'
    for ep in range(1,5):
        p=run/f'epoch{ep}';d=read(p/'COMPLETE.json');ranks=[read(p/f'rank{rank:02d}_FINAL.json') for rank in range(16)]
        assert d['calls']==0 and d['engineering_only'] and len({r['weights_sha256'] for r in ranks})==1 and any(v['gradient']>0 for v in d['trace'])
    atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_LIGHT_READOUT_REAL16',time=stamp(),native_DiT_calls=0,all16ranks_equal=True),True)


def score_pack():
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==3
    out=BASE/'score_pack';out.mkdir(parents=True,exist_ok=True);children=[]
    for j,path in enumerate(read(BASE/'CONFIGS.json')['configs']):
        name=read(path)['name'];log=(out/f'{name}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',path],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,name))
    failed=[]
    for child,log,name in children:
        result=child.wait();log.close()
        if result:failed.append((name,result))
    assert not failed,failed
    atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_LIGHT_CONTROL_THREE_FH_MODELS',time=stamp(),one_training_per_GPU=True),True)


def accept():
    check_code();import numpy as np
    models=[];meta=read(NV/'resources/DATA.json');stats={p:[] for p in ['TRAIN','TUNE','TEST']}
    for path in read(BASE/'CONFIGS.json')['configs']:
        cfg=read(path);wf=Path(cfg['workflow_root']);run=wf/'scorers'/cfg['name']/'formal';done=read(run/'COMPLETE.json');epoch=done['main_epoch']
        curves=[read(run/f'epoch{ep}/evaluation/TUNE/COMPLETE.json') for ep in range(5)];assert epoch==max(curves,key=lambda r:(r['PDMS'],-r['epoch']))['epoch']
        for ep in range(1,5):
            d=read(wf/'runs'/cfg['name']/f'formal/epoch{ep}/COMPLETE.json');assert d['calls']==0 and d['exposed']==32768 and any(t['gradient']>0 for t in d['trace'])
            assert read(run/f'epoch{ep}/COMPLETE.json')['exposed']==85813
        assert read(wf/'predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434
        truth=np.load(read(cfg['behavior_teacher'])['components_path'],mmap_mode='r') if 'components_path' in read(cfg['behavior_teacher']) else np.load(cfg['components_path'],mmap_mode='r')
        rows=[]
        for pop in stats:
            p=run/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json';d=read(p);z=np.load(d['result']['path']);ids=np.array(meta['indices'][pop]);assert np.array_equal(ids,z['indices']);choice=z['scores'].argmax(1);actual=np.array(truth[ids,choice,:,0])*100
            assert np.array_equal(choice,z['choice']) and abs(actual-z['selected_per_noise']).max()<1e-10 and abs(actual.mean()-d['PDMS'])<1e-10
            stats[pop].append(float(actual.mean()));rows.append(dict(population=pop,PDMS=d['PDMS'],delta=d['delta'],source=ref(p)))
        models.append(dict(name=cfg['name'],seed=cfg['seed'],epoch=epoch,rows=rows,TUNE=next(r['PDMS'] for r in rows if r['population']=='TUNE'),config=ref(path)))
    summary={pop:dict(mean=float(np.mean(v)),SD=float(np.std(v,ddof=1)),values=v) for pop,v in stats.items()}
    representative=max(models,key=lambda m:m['TUNE'])
    atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_MATCHED_LIGHT_CONTROL_FULL_THREE_SEEDS',time=stamp(),models=models,statistics=summary,representative=representative,all_TRAIN_TUNE_TEST_complete=True,matching='same K8/L1.5 feedback, teacher ids, four-epoch exposure, endpoint objective and native FH initialization; lightweight random init/learning rate and model capacity declared separately',no_test_epoch_selection=True),True)
    target=BASE/'deployment_v1';source=read(ROOT/'stage7_deployment/PROTOCOL.json');cfg=read(representative['config']['path']);wf=Path(cfg['workflow_root']);entry=dict(name='RL_LIGHT_K8_L15',Base_only=False,config=representative['config'],auxiliary=ref(wf/'runs'/cfg['name']/'formal/epoch4/weights.pt'),scorer=ref(wf/'scorers'/cfg['name']/f'formal/epoch{representative["epoch"]}/weights.pt'),selected_by='complete TUNE only')
    atomic(target/'PROTOCOL.json',dict(source,time=stamp(),entries=[entry],source_light_control=ref(BASE/'ACCEPTANCE.json')),True)


def benchmark(a):
    import b13_deployment as kernel
    kernel.BASE=BASE/'deployment_v1';a.name='RL_LIGHT_K8_L15'
    kernel.benchmark(a) if a.action=='benchmark' else kernel.true_scores(a)


def report():
    check_code();from b13_deployment_summary import summarize
    from b13_report import write,table,e
    d=read(BASE/'ACCEPTANCE.json');performance,_=summarize(BASE/'deployment_v1/formal/RL_LIGHT_K8_L15');core=read(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json')['records'][1]
    statistics=read(ROOT/'stage2_strength/ACCEPTANCE.json')['summary'];rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        main=next(r for r in statistics if r['dose']=='L15' and r['population']==pop);r=d['statistics'][pop];rows.append([pop,f'{r["mean"]:.4f}',f'{r["SD"]:.4f}',f'{main["PDMS_mean"]:.4f}',f'{main["PDMS_mean"]-r["mean"]:+.4f}'])
    artifact=write('stage3b_selection_bridge.html','选择侧对照：轻量读出与三步行为预估',[('研究问题','<p>保持原RL、K8／1.5力度、同一真实候选反馈和单前视，比较直接读取接口Token与车辆状态的两层注意力网络，以及继承原动作模型的三步行为预估。选择端都从原生DrivoR初始化，使用相同完整真实TRAIN和四轮监督。</p>'),('完整结果',table(['范围','轻量三seed均值','轻量seed SD','三步均值','三步−轻量'],rows)+'<p>相同32768教师样本、四轮和归一化终态MSE；轻量从随机初始化、学习率1e−4，三步继承原G、学习率1e−5。比较的是两条完整候选编码路线，不将差异仅归因于层数、参数量或去噪调用次数。</p>'),('原图参考开销',table(['路线','P50 ms','P95 ms','峰值GiB','并行重叠P50 ms'],[[name,f'{r["latency_ms"]["P50"]:.2f}',f'{r["latency_ms"]["P95"]:.2f}',f'{r["peak_allocated_GiB"]:.2f}',f'{r["overlap_ms"]["P50"]:.2f}'] for name,r in [('轻量',performance),('三步',core)]])+'<p>同128场景原图、五次重复和同型号单卡。全部候选联合评分，选中后完整运行一次原G；没有生成全部真实候选。分段与重叠来源保留在原始计时记录，不能相加中位数代替总延迟。</p>'),('复核来源','<details><summary>配置、完整数字与计时验收</summary><p><code>'+e(BASE/'ACCEPTANCE.json')+'</code></p><p><code>'+e(BASE/'deployment_v1/formal/RL_LIGHT_K8_L15/ACCEPTANCE.json')+'</code></p></details>')],finalizing=True)
    atomic(BASE/'FINAL_DELIVERY.json',dict(status='PASS_B13_LIGHT_VS_THREE_STEP_CONTROL_AND_COST',time=stamp(),report=artifact,ordinary=ref(BASE/'ACCEPTANCE.json'),performance=performance,comparison_core=ref(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json')),True)


def dispatch():
    check_code();code=Path(__file__).parent;p=code/'b13_light_control.py';tasks=[];prefix='b13_r087_light_control'
    tasks.append(submit(prefix+'_prepare',p,['prepare'],cpu=8,priority=74));tasks.append(submit(prefix+'_DSW',p,['smoke'],gpu=1,cpu=12,needs=[need(BASE/'CONFIGS.json','READY_B13_MATCHED_LIGHT_READOUT_CONTROL')],priority=75))
    first=ROOT/'configs/selector_control/LIGHT_S20261026.json';run=BASE/'workflow/runs/LIGHT_READOUT_S20261026/real16/COMPLETE.json'
    tasks.append(submit(prefix+'_real16',code/'b13_v1_launch.py',['launch','--config',first,'--scope','real16','--steps',2],gpu=16,cpu=80,needs=[need(BASE/'DSW_GATE.json','PASS_B13_LIGHT_READOUT_DSW')],priority=77));tasks.append(submit(prefix+'_real16_gate',p,['gate'],cpu=16,needs=[need(run,'COMPLETE_B13_CORE_COURSE')],priority=74));pred=[]
    for s in [20261026,20261027,20261028]:
        path=ROOT/f'configs/selector_control/LIGHT_S{s}.json';name=f'LIGHT_READOUT_S{s}'
        tasks.append(submit(prefix+f'_S{s}_train',code/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,needs=[need(BASE/'REAL16_GATE.json','PASS_B13_LIGHT_READOUT_REAL16')],priority=82));tasks.append(submit(prefix+f'_S{s}_predict',code/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,needs=[need(BASE/'workflow/runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=83));pred.append(need(BASE/'workflow/predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit(prefix+'_FH',p,['score_pack'],gpu=3,cpu=32,needs=pred,priority=84));tasks.append(submit(prefix+'_accept',p,['accept'],cpu=24,needs=[need(BASE/'score_pack/COMPLETE.json','COMPLETE_B13_LIGHT_CONTROL_THREE_FH_MODELS')],priority=74))
    tasks.append(submit(prefix+'_cost_DSW',p,['benchmark','--scope','DSW'],gpu=1,cpu=12,needs=[need(BASE/'deployment_v1/PROTOCOL.json','FROZEN_B13_RAW_DEPLOYMENT_PROTOCOL')],priority=85));tasks.append(submit(prefix+'_cost_formal',p,['benchmark'],gpu=1,cpu=16,needs=[need(BASE/'deployment_v1/DSW/RL_LIGHT_K8_L15/COMPLETE.json','PASS_B13_RAW_DEPLOYMENT_DSW')],priority=86));tasks.append(submit(prefix+'_cost_audit',p,['audit'],cpu=16,needs=[need(BASE/'deployment_v1/formal/RL_LIGHT_K8_L15/COMPLETE.json','COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT')],priority=84));tasks.append(submit(prefix+'_report',p,['report'],cpu=16,needs=[need(BASE/'deployment_v1/formal/RL_LIGHT_K8_L15/ACCEPTANCE.json','PASS_B13_RAW_END_TO_END_AND_TRUE_PDMS')],priority=84))
    atomic(ROOT/'resources/submissions/r087_light_control.json',dict(time=stamp(),tasks=tasks,planned_selector_side_control_not_new_grid=True),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','gate','score_pack','accept','benchmark','audit','report','dispatch']);p.add_argument('--scope',default='formal');a=p.parse_args()
    benchmark(a) if a.action in ['benchmark','audit'] else globals()[a.action]()
