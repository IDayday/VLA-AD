"""Fixed native policies: candidate-order equivariance, no training or TEST tuning."""
from b13_common import *
import argparse,math
BASE=ROOT/'supplement_20261106_e2e/scoring_scene_pair_check'
FAMILIES=['IL','RL']


def prepare():
    import numpy as np
    meta=read(NV/'resources/DATA.json');train=np.array(meta['indices']['TRAIN']);mapping=np.full(115434,-1,np.int64);rng=np.random.default_rng(2026110607)
    for i in meta['indices']['TEST']:
        while True:
            j=int(train[rng.integers(len(train))])
            if meta['rows'][i]['session']!=meta['rows'][j]['session']:break
        mapping[i]=j
    path=BASE/'SCENE_MAPPING.npy';path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists();np.save(path,mapping)
    atomic(BASE/'PREPARATION.json',dict(status='FROZEN_LABEL_INDEPENDENT_CROSS_SESSION_SCENE_PAIR_CHECK',time=stamp(),mapping=ref(path),TRAIN_sources_only=True,no_source_or_target_quality_labels_used=True,no_navigation_or_speed_matching=True),True)


def worker(a):
    environment('scoring_scene_pair/'+a.scope+'/'+str(a.rank),'drivor');check_code();import numpy as np,torch
    from b8s2_model_v1 import native_parts,KEYS,proxy as v1_proxy
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False);s8=W/'1028-drivor_trajectory_selection_batch8/stage2'
    scene=np.load(s8/'cache/native_scene_v1/scene.npy',mmap_mode='r');ego=np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r');meta=read(NV/'resources/DATA.json');records=[];mapping=__import__('numpy').load(BASE/'SCENE_MAPPING.npy')
    for family in FAMILIES:
        contract=read(ROOT/'supplement_20261106_e2e/native_scorer_transfer'/family/'CONFIG.json')
        ids=np.array(meta['indices']['TEST']);batches=list(range(0,len(ids),128));batches=batches[:1] if a.scope=='DSW' else batches
        for model in contract['models']:
            scorer=Path(model['workflow'])/'scorers'/model['name']/'formal';epoch=read(scorer/'SELECTION.json')['epoch'];saved=torch.load(scorer/f'epoch{epoch}/weights.pt',map_location='cpu',weights_only=False)
            parts['attention'].load_state_dict(saved['attention']);parts['heads'].load_state_dict(saved['heads'])
            pred=read(model['source_prediction']['path'])
            with np.load(pred['result']['path']) as z:
                assert np.array_equal(z['indices'],np.arange(115434))
                with torch.inference_mode():
                    plan=torch.tensor(z['trajectories'],device='cuda');query=torch.cat([parts['position'](plan[i:i+256].flatten(2)) for i in range(0,115434,256)]);del plan
            index=[];scores=[];permuted=[];orders=[];reference=read(scorer/f'epoch{epoch}/evaluation/TEST/COMPLETE.json')
            def score(q,m,e):
                h=parts['attention'](q,m)+e;logits=torch.stack([parts['heads'][k](h).squeeze(-1) for k in KEYS],-1)
                if family=='RL':return v1_proxy(logits)
                nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1);weighted=torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.);return 10.*nc+13.*dac+6.*ddc+weighted
            with torch.inference_mode():
                for st in batches[a.rank::a.world]:
                    ii=ids[st:st+128];q=query[ii];mem=torch.tensor(np.array(scene[ii,:16]),device='cuda');e=torch.tensor(np.array(ego[ii]),device='cuda');K=q.shape[1]
                    source=mapping[ii];wrong=torch.tensor(np.array(scene[source,:16]),device='cuda')
                    direct=score(q,mem,e);restored=score(q,wrong,e)
                    index.extend(ii.tolist());scores.append(direct.cpu().numpy());permuted.append(restored.cpu().numpy());orders.append(source)
            result=npz(BASE/a.scope/f'rank{a.rank:02d}'/(family+'_'+str(model['seed'])+'.npz'),indices=np.array(index),scores=np.concatenate(scores),reordered_scores=np.concatenate(permuted),scene_sources=np.concatenate(orders))
            records.append(dict(family=family,seed=model['seed'],epoch=epoch,result=result,source_config=model['config'],source_primary=ref(scorer/f'epoch{epoch}/evaluation/TEST/COMPLETE.json')));del query
            atomic(BASE/a.scope/f'rank{a.rank:02d}/LIVE.json',dict(time=stamp(),done=len(records),total=6,seed=model['seed'],family=family))
    atomic(BASE/a.scope/f'rank{a.rank:02d}/COMPLETE.json',dict(status='COMPLETE_SCORING_SCENE_PAIR_RANK',time=stamp(),rank=a.rank,world=a.world,records=records),True)


def smoke():
    assert __import__('socket').gethostname().startswith('dsw-')
    worker(argparse.Namespace(scope='DSW',rank=0,world=1))
    import numpy as np
    checks=[]
    for r in read(BASE/'DSW/rank00/COMPLETE.json')['records']:
        with np.load(r['result']['path']) as z:
            assert len(z['indices'])==128 and np.isfinite(z['scores']).all() and np.isfinite(z['reordered_scores']).all()
            err=float(abs(z['scores']-z['reordered_scores']).max())
            checks.append(dict(family=r['family'],seed=r['seed'],score_error=err,choice_changes=int((z['scores'].argmax(1)!=z['reordered_scores'].argmax(1)).sum())))
    atomic(BASE/'DSW_GATE.json',dict(status='PASS_SCORING_SCENE_PAIR_DSW',time=stamp(),checks=checks),True);print('SCORING_SCENE_PAIR_DSW_PASS',flush=True)


def pool():
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=BASE/'FORMAL';folder.mkdir(parents=True,exist_ok=True);children=[]
    for rank,device in enumerate(devices):
        log=(folder/f'worker{rank:02d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',__file__,'worker','--scope','FORMAL','--rank',str(rank),'--world','16'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((p,log))
    for child,log in children:rc=child.wait();log.close();assert rc==0
    atomic(BASE/'POOL_COMPLETE.json',dict(status='COMPLETE_SCORING_SCENE_PAIR_REAL16_FULL_TEST',time=stamp(),models=6),True)


def report():
    check_code();import numpy as np
    from b13_report import write,table
    from b13_finalize_reports import validate_html
    meta=read(NV/'resources/DATA.json');ids=np.array(meta['indices']['TEST']);ranks=[read(BASE/f'FORMAL/rank{rank:02d}/COMPLETE.json') for rank in range(16)];rows=[];checks=[]
    for family in FAMILIES:
        differences=[]
        for training_seed in [20261026,20261027,20261028]:
            chunks=[]
            for rank in ranks:
                r=next(x for x in rank['records'] if x['family']==family and x['seed']==training_seed)
                with np.load(r['result']['path']) as x:chunks.append({k:x[k].copy() for k in x.files})
            joined={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]};lookup={int(i):j for j,i in enumerate(joined['indices'])};assert len(lookup)==len(ids);order=np.array([lookup[int(i)] for i in ids]);score=joined['scores'][order];wrong=joined['reordered_scores'][order];sources=joined['scene_sources'][order];assert np.isfinite(wrong).all()
            assert all(meta['rows'][int(i)]['session']!=meta['rows'][int(j)]['session'] for i,j in zip(ids,sources))
            reference=read(r['source_primary']['path'])
            with np.load(reference['result']['path']) as x:
                assert np.array_equal(x['indices'],ids);error=float(abs(score-x['scores']).max());assert error<1e-4 and np.array_equal(score.argmax(1),x['choice'])
            cfg=read(r['source_config']['path']);correct_choice=score.argmax(1);wrong_choice=wrong.argmax(1)
            if family=='RL':
                truth=np.load(cfg['components_path'],mmap_mode='r');correct=np.array(truth[ids,correct_choice,:,0])*100;bad=np.array(truth[ids,wrong_choice,:,0])*100
            else:
                from b13_v2_policy_math import compose
                proof=read(cfg['feedback']);t=np.array(np.load(proof['arrays']['terms'],mmap_mode='r')[ids]);edge=np.array(np.load(proof['arrays']['edge'],mmap_mode='r')[ids]);previous=np.load(proof['previous']);where={int(i):j for j,i in enumerate(ids)};prev=np.array([where.get(int(previous[i]),-1) for i in ids]);correct=compose(t,edge,prev,correct_choice);bad=compose(t,edge,prev,wrong_choice)
            delta=(bad-correct).mean(1);differences.append(delta);changed=int((correct_choice!=wrong_choice).sum());rows.append([family,training_seed,len(ids),changed,f'{100*changed/len(ids):.2f}%',f'{correct.mean():.4f}',f'{bad.mean():.4f}',f'{delta.mean():+.4f}']);checks.append(dict(family=family,seed=training_seed,canonical_score_max_error=error,choice_changes=changed,source_TRAIN_only=True,all_sources_cross_session=True,actual_policy_scores_recomputed=True))
        delta=np.array(differences).mean(0);session=np.array([meta['rows'][int(i)]['session'] for i in ids]);names,inverse=np.unique(session,return_inverse=True);counts=np.bincount(inverse);sums=np.bincount(inverse,weights=delta);draws=np.random.default_rng(2026110607).integers(len(names),size=(5000,len(names)));ci=np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist();checks.append(dict(family=family,three_seed_mean_delta=float(delta.mean()),session95CI=ci))
    artifact=write('supplement_scoring_scene_pair.html','评分需要正确匹配当前场景吗？',[
        ('冻结正式模型的完整TEST扰动',table(['分支','seed','场景','选择改变数','改变比例','正确场景','错配场景','真实分差'],rows)+'<p>IL使用ePDMS，RL使用PDMS。候选库、A3预测、车辆状态和评分权重均保持不变，只把评分视觉换成另一训练会话的前视记忆。原驾驶VLM仍读取当前场景，最终物理轨迹和评价真值也来自当前场景。普通S0选择沿用五噪声，IL重算整组政策EC。</p>'),
        ('为什么做这个诊断','<p>前面的重新匹配训练消融已发现独立评分视觉有用。本项进一步冻结所有权重，只打断场景与候选的对应。如果视觉只给每个候选加上同一个场景常数，换图不会改变专家排序；若换图改变选择且损失真实分数，则支持当前评分确实利用场景相关的候选差别。</p><p>这不是新的普通部署方案，也不是图像信息量的严格上限实验。随机异会话视觉与车辆状态可能失配；没有做导航或速度匹配，不能定位具体依赖道路边界、对象还是其他线索，更不能证明所有细微关系已经学准。</p>'),
        ('来源和边界','<p>替换来源在执行前由固定随机数从真实TRAIN选择，保证会话不同；不读取来源或目标的真实分数选择图像。六个正式冻结模型、同一份来源映射、完整12146 TEST，不训练或选择新权重。canonical原场景评分首先严格复现原正式结果。DSW128先验证后，再用真实16卡分片；所有变化和负面结果均保留。</p><details><summary>可复核文件</summary><p>来源映射、模型身份、逐例结果和验收保存在<code>'+str(BASE)+'</code>。结果是冻结模型的输入扰动诊断，不改正式主指标；没有新增在线九轨迹生成。</p></details>')],finalizing=True,notice='正确场景配对的压力诊断，不是重新训练的消融主成绩，也不是新模型。')
    atomic(BASE/'REPORT_DELIVERY.json',dict(status='PASS_SCORING_SCENE_PAIR_FULL_TEST_REPORT',time=stamp(),report=artifact,checks=checks,HTML_validation=validate_html(artifact['path'])),True);print('SCORING_SCENE_PAIR_REPORT_PASS',checks,flush=True)


def dispatch():
    tasks=[submit('b13_r176_scoring_scene_pair_full16',__file__,['pool'],gpu=16,cpu=96,needs=[need(BASE/'DSW_GATE.json','PASS_SCORING_SCENE_PAIR_DSW')],priority=650),submit('b13_r176_scoring_scene_pair_report',__file__,['report'],cpu=32,needs=[need(BASE/'POOL_COMPLETE.json','COMPLETE_SCORING_SCENE_PAIR_REAL16_FULL_TEST')],priority=630)]
    atomic(ROOT/'resources/submissions/r176_scoring_scene_pair_check.json',dict(time=stamp(),tasks=tasks),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','worker','pool','report','dispatch']);p.add_argument('--scope',default='FORMAL');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args();worker(a) if a.action=='worker' else globals()[a.action]()
