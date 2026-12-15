"""Coarse native-core ablation: no independent scoring visual memory, matched F/H."""
from b13_common import *
import argparse,math
BASE=ROOT/'supplement_20261106_e2e/no_scorer_visual_memory'
FAMILIES=['IL','RL']


def prepare():
    for family in FAMILIES:
        source=read(ROOT/'supplement_20261106_e2e/native_scorer_transfer'/family/'CONFIG.json');items=[]
        for m in source['models']:
            old=read(m['config']['path']);name=family+'_ZERO_SCORE_SCENE_S'+str(m['seed']);wf=BASE/family/'workflow'
            cfg=dict(old,name=name,workflow_root=str(wf),scoring_scene_memory_zero=True,source_core_config=m['config'])
            path=BASE/family/'configs'/(name+'.json');atomic(path,cfg,True)
            pred=m['source_prediction'];d=read(pred['path']);assert d['scenes']==115434
            alias=wf/'predictions'/name/'formal/COMPLETE.json';atomic(alias,dict(d,alias_of=pred,scoring_memory_ablation_only=True),True)
            items.append(dict(m,own_config=ref(path),own_name=name))
        atomic(BASE/family/'CONFIG.json',dict(status='PREPARED_MATCHED_NO_SCORER_VISUAL_MEMORY',time=stamp(),family=family,models=items,only_independent_scoring_memory_removed=True,upstream_A3_predictions_exactly_reused=True),True)
    print('NO_SCORER_SCENE_PREPARED',flush=True)


def worker(a):
    environment('no_score_scene/'+a.scope+'/'+a.family+'/'+str(a.rank),'drivor');check_code()
    import numpy as np,torch
    from b8s2_model_v1 import native_parts,KEYS,proxy as v1_proxy
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False);ids=np.array(read(NV/'resources/DATA.json')['indices']['TUNE'][:128]);records=[]
    s8=W/'1028-drivor_trajectory_selection_batch8/stage2';ego=np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r')
    for m in read(BASE/a.family/'CONFIG.json')['models']:
        pred=read(m['source_prediction']['path'])
        with np.load(pred['result']['path']) as z:plans=z['trajectories'][ids]
        scores=[];out=[]
        with torch.inference_mode():
            for block in range(a.rank,16,a.world):
                local=np.arange(block*8,(block+1)*8);ii=ids[local]
                q=parts['position'](torch.tensor(plans[local],device='cuda').flatten(2));memory=torch.zeros((8,16,q.shape[-1]),device='cuda',dtype=q.dtype)
                assert not torch.count_nonzero(memory)
                h=parts['attention'](q,memory)+torch.tensor(np.array(ego[ii]),device='cuda')
                logits=torch.stack([parts['heads'][k](h).squeeze(-1) for k in KEYS],-1)
                if a.family=='RL':v=v1_proxy(logits)
                else:
                    nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
                    weighted=torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
                    v=10.*nc+13.*dac+6.*ddc+weighted
                scores.append(v.cpu().numpy());out.extend(ii.tolist())
        records.append(dict(seed=m['seed'],arrays=npz(BASE/a.family/a.scope/f'rank{a.rank:02d}'/(str(m['seed'])+'.npz'),indices=np.array(out),scores=np.concatenate(scores))))
    atomic(BASE/a.family/a.scope/f'rank{a.rank:02d}/COMPLETE.json',dict(status='PASS_NO_SCORER_SCENE_INFERENCE_RANK',time=stamp(),rank=a.rank,world=a.world,records=records,zero_scoring_memory=True),True)


def smoke():
    assert __import__('socket').gethostname().startswith('dsw-')
    import torch
    assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>80*(1<<30)
    code=Path(__file__).parent;proofs=[]
    for family in FAMILIES:
        if not (BASE/family/'DSW_PARITY/rank00/COMPLETE.json').exists():worker(argparse.Namespace(family=family,scope='DSW_PARITY',rank=0,world=1))
        contract=read(BASE/family/'CONFIG.json');cfg=contract['models'][0]['own_config']['path']
        kernel=code/('b13_il_score_no_scene.py' if family=='IL' else 'b13_v1_score_no_scene.py')
        scope='DSW_SMOKE' if family=='IL' else 'DSW_SMOKE_v2'
        own=read(cfg);folder=Path(own['workflow_root'])/'scorers'/own['name']/scope
        if not (folder/'COMPLETE.json').exists():
            log=BASE/family/(scope+'.log')
            arguments=[sys.executable,'-u','-B',str(kernel),'--config',cfg,'--scope',scope,'--steps','1']+(['--small'] if family=='RL' else [])
            with log.open('x') as f:subprocess.run(arguments,stdout=f,stderr=subprocess.STDOUT,check=True)
        done=read(folder/'COMPLETE.json');assert done['engineering_only']
        init=read(folder/'INITIALIZATION.json');assert init['scoring_scene_memory_zero']
        for e in range(1,5):
            epoch=read(folder/f'epoch{e}/COMPLETE.json');assert epoch['exposed']==64 and any(r['gradient']>0 for r in epoch['trace'])
        before=torch.load(folder/'epoch0/weights.pt',map_location='cpu',weights_only=False);after=torch.load(folder/'epoch1/weights.pt',map_location='cpu',weights_only=False)
        assert any(not torch.equal(v,after[k][n]) for k in ['attention','heads'] for n,v in before[k].items())
        proofs.append(dict(family=family,DSW_complete=ref(folder/'COMPLETE.json'),nonzero_parameter_update=True,zero_memory_and_four_positive_gradient_steps=True))
    atomic(BASE/'DSW_GATE.json',dict(status='PASS_NO_SCORER_SCENE_DSW',time=stamp(),proofs=proofs),True)
    print('NO_SCORER_SCENE_DSW_PASS',flush=True)


def real16(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    children=[];folder=BASE/'REAL16_LOGS';folder.mkdir(parents=True,exist_ok=True)
    for rank,device in enumerate(devices):
        log=(folder/f'rank{rank:02d}.log').open('x')
        # Both families on each card, sequentially, no concurrent training.
        child=subprocess.Popen([sys.executable,'-u','-B',__file__,'worker_pair','--scope','REAL16','--rank',str(rank),'--world','16'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log))
    for child,log in children:
        rc=child.wait();log.close();assert rc==0
    errors=[]
    import numpy as np
    for family in FAMILIES:
        source=read(BASE/family/'DSW_PARITY/rank00/COMPLETE.json')
        ranks=[read(BASE/family/f'REAL16/rank{r:02d}/COMPLETE.json') for r in range(16)]
        for m in source['records']:
            with np.load(m['arrays']['path']) as x:
                idx=[];values=[]
                for d in ranks:
                    assert d['world']==16 and d['zero_scoring_memory']
                    rec=next(r for r in d['records'] if r['seed']==m['seed'])
                    with np.load(rec['arrays']['path']) as z:idx.extend(z['indices'].tolist());values.extend(z['scores'].tolist())
                ix=np.argsort(idx);jx=np.argsort(x['indices']);assert np.array_equal(np.array(idx)[ix],x['indices'][jx]);v=np.array(values)[ix];u=x['scores'][jx];error=float(abs(v-u).max());assert error<1e-4 and np.array_equal(v.argmax(1),u.argmax(1));errors.append(error)
    atomic(BASE/'REAL16_GATE.json',dict(status='PASS_NO_SCORER_SCENE_REAL16',time=stamp(),ranks=16,scenes_per_model=128,models=6,maximum_score_error=max(errors),DSW_choices_equal=True),True)
    print('NO_SCORER_SCENE_REAL16_PASS',flush=True)


def score_pack():
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==6
    items=[(family,m) for family in FAMILIES for m in read(BASE/family/'CONFIG.json')['models']];children=[];folder=BASE/'TRAIN_LOGS';folder.mkdir(parents=True,exist_ok=True)
    for device,(family,m) in zip(devices,items):
        kernel=Path(__file__).parent/('b13_il_score_no_scene.py' if family=='IL' else 'b13_v1_score_no_scene.py');log=(folder/(m['own_name']+'.log')).open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(kernel),'--config',m['own_config']['path']],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log))
    for child,log in children:rc=child.wait();log.close();assert rc==0
    atomic(BASE/'SCORERS_COMPLETE.json',dict(status='COMPLETE_NO_SCORER_SCENE_FH_SIX_MODELS',time=stamp(),models=6,one_process_per_GPU=True),True)


def report(a):
    check_code();import numpy as np
    from b13_report import write,table
    from b13_finalize_reports import validate_html
    family=a.family;contract=read(BASE/family/'CONFIG.json');meta=read(NV/'resources/DATA.json');rows=[];checks=[];seedrows=[];paired=None
    assert read(BASE/'REAL16_GATE.json')['status']=='PASS_NO_SCORER_SCENE_REAL16'
    for pop in ['TRAIN','TUNE','TEST']:
        own=[];core=[];baselines=[]
        for m in contract['models']:
            cfg=read(m['own_config']['path']);folder=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal';d=read(folder/'COMPLETE.json');assert not d['engineering_only']
            initial=read(folder/'INITIALIZATION.json');assert initial['scoring_scene_memory_zero'] and initial['no_historical_learned_init']
            metric='ePDMS' if family=='IL' else 'PDMS';curves=[read(folder/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)]
            epoch=read(folder/'SELECTION.json')['epoch'];assert epoch==d['main_epoch']==max(curves,key=lambda r:(r[metric],-r['epoch']))['epoch']
            for e in range(1,5):
                r=read(folder/f'epoch{e}/COMPLETE.json');assert r['exposed']==85813 and any(t['gradient']>0 for t in r['trace'])
            receipt=read(folder/f'epoch{epoch}/evaluation'/pop/'COMPLETE.json');original=Path(m['workflow'])/'scorers'/m['name']/'formal';ce=read(original/'SELECTION.json')['epoch'];refrow=read(original/f'epoch{ce}/evaluation'/pop/'COMPLETE.json')
            with np.load(receipt['result']['path']) as z,np.load(refrow['result']['path']) as x:
                ix=z['indices'];assert np.array_equal(ix,x['indices']) and np.array_equal(ix,np.array(meta['indices'][pop])) and np.array_equal(z['choice'],z['scores'].argmax(1))
                if family=='RL':
                    raw=np.load(cfg['components_path'],mmap_mode='r');truth=np.array(raw[ix,z['choice'],:,0])*100;base=np.array(raw[ix,0,:,0])*100
                else:
                    from b13_v2_policy_math import compose
                    proof=read(cfg['feedback']);terms=np.load(proof['arrays']['terms'],mmap_mode='r');edges=np.load(proof['arrays']['edge'],mmap_mode='r');previous=np.load(proof['previous']);lookup={int(i):j for j,i in enumerate(ix)};prev=np.array([lookup.get(int(previous[i]),-1) for i in ix]);t=np.array(terms[ix]);edge=np.array(edges[ix]);truth=compose(t,edge,prev,z['choice']);base=compose(t,edge,prev,np.zeros(len(ix),np.int64))
                assert np.max(abs(truth-z['selected_per_noise']))<1e-9 and abs(truth.mean()-receipt[metric])<1e-9
                own.append(truth.mean(1));core.append(x['selected_per_noise'].mean(1));baselines.append(base.mean(1))
            seedrows.append([m['seed'],pop,epoch,f'{own[-1].mean():.4f}',ce,f'{core[-1].mean():.4f}']);checks.append(dict(seed=m['seed'],population=pop,scenes=len(ix),actual_selected_policy_recomputed=True))
        own=np.array(own);core=np.array(core);baselines=np.array(baselines)
        rows.append([pop,len(ix),f'{baselines.mean():.4f}',f'{own.mean():.4f}',f'{own.mean(1).std(ddof=1):.4f}',f'{core.mean():.4f}',f'{own.mean()-baselines.mean():+.4f}',f'{own.mean()-core.mean():+.4f}'])
        if pop=='TEST':
            expected=90.57777609926552 if family=='IL' else 92.40739184664649;assert abs(core.mean()-expected)<1e-9
            delta=(own-core).mean(0);sessions=np.array([meta['rows'][int(i)]['session'] for i in ix]);names,inverse=np.unique(sessions,return_inverse=True);count=np.bincount(inverse);sums=np.bincount(inverse,weights=delta);draws=np.random.default_rng(2026110606).integers(len(names),size=(5000,len(names)));ci=np.quantile(sums[draws].sum(1)/count[draws].sum(1),[.025,.975]).tolist()
            paired=dict(ordinary_mean=float(own.mean()),formal_mean=float(core.mean()),delta=float(delta.mean()),training_seed_SD=float(own.mean(1).std(ddof=1)),Base=float(baselines.mean()),session95CI=ci)
    artifact=write('supplement_'+family.lower()+'_no_scoring_scene.html',family+'核心：评分分支还需要独立读取视觉吗？',[
        ('完整普通结果',table(['范围','场景','Base','评分记忆置零','seed SD','正式完整场景','ΔBase','Δ正式核心'],rows)+f'<p>TEST对正式方法差{paired["delta"]:+.4f}，5000次会话配对区间[{ci[0]:+.4f}, {ci[1]:+.4f}]。普通模型从S0信息固定一个专家或Base，沿用于五噪声；不是Oracle。</p>'),
        ('只取消评分分支独立的场景记忆','<p>候选库、力度、原三个A3及其实际完整预测完全不变；F/H仍联合比较全部候选，使用车辆状态、行为查询和相同注意力/六分项头。唯一把评分输入的16个视觉场景Token全部置零，训练和评价一致，并从原生DrivoR重新匹配训练。</p><p>这不是移除全部视觉信息。驾驶VLM和辅助A3仍含前视观测；本项判断它们的行为摘要能否替代评分分支独立读图，而不把差值归于新增摄像头、专家、GT配对或子空间。</p>'),
        ('重复、初始化与完整选模',table(['seed','范围','本组TUNE选轮','本组普通分','正式选轮','正式普通分'],seedrows)+'<p>F/H从相同原生DrivoR权重，85813×4真实曝光、相同六分项与分差目标、完整TUNE选0—4轮。三个seed对应原A3与独立F/H，不是集成。DSW实际非零梯度和参数更新、冻结部件检查完成，16张实际设备与DSW输入/分数/选择一致；完整人口逐例重算实际物理评分。</p>'),
        ('解释范围','<p>置零是明确删除这一路输入，不是训练更强的无图像生成器；相同架构在恒定记忆下仍保留候选间注意力、残差和车辆状态。结果限定在相同F/H预算，不证明任何行为摘要都不能携带足够场景细节。预训练本身的成本仍存在，未增加端到端时延实测，不能把省掉这支读图直接换算成毫秒收益。原主方法报告不变；TEST已有历史使用，不称全新盲测。</p><details><summary>证据与复核</summary><p>配置、源A3预测身份、DSW/真实16卡、六个独立训练及完整选择结果位于<code>'+str(BASE/family)+'</code>。IL普通成绩含实际整组政策EC。</p></details>')],finalizing=True,notice='核心输入来源的粗粒度端到端消融；删除独立评分视觉，保留原驾驶视觉和辅助行为。')
    atomic(BASE/family/'REPORT_DELIVERY.json',dict(status='PASS_NO_SCORER_VISUAL_MEMORY_ORDINARY_REPORT',time=stamp(),report=artifact,TEST_comparison=paired,checks=checks,HTML_validation=validate_html(artifact['path'])),True);print('NO_SCORER_SCENE_REPORT_PASS',family,paired,flush=True)


def dispatch():
    check_code();code=Path(__file__).parent;tasks=[]
    tasks.append(submit('b13_r169_no_score_scene_real16',__file__,['real16'],gpu=16,cpu=80,needs=[need(BASE/'DSW_GATE.json','PASS_NO_SCORER_SCENE_DSW')],priority=630))
    tasks.append(submit('b13_r169_no_score_scene_FH',__file__,['score_pack'],gpu=6,cpu=80,needs=[need(BASE/'REAL16_GATE.json','PASS_NO_SCORER_SCENE_REAL16')],priority=645))
    for family in FAMILIES:tasks.append(submit('b13_r169_no_score_scene_'+family.lower()+'_report',__file__,['report','--family',family],cpu=32,needs=[need(BASE/'SCORERS_COMPLETE.json','COMPLETE_NO_SCORER_SCENE_FH_SIX_MODELS')],priority=630))
    atomic(ROOT/'resources/submissions/r169_no_scoring_scene_v1.json',dict(time=stamp(),tasks=tasks,models=6,only_scoring_visual_memory_removed=True),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','worker_pair','smoke','real16','score_pack','report','dispatch']);p.add_argument('--family',choices=FAMILIES);p.add_argument('--scope',default='REAL16');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args()
    if a.action=='worker_pair':
        for a.family in FAMILIES:worker(a)
    elif a.action in ['worker','real16','report']:globals()[a.action](a)
    else:globals()[a.action]()
