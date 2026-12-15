"""Fixed native policies: candidate-order equivariance, no training or TEST tuning."""
from b13_common import *
import argparse,math
BASE=ROOT/'supplement_20261106_e2e/candidate_order_check'
FAMILIES=['IL','RL']


def worker(a):
    environment('candidate_order/'+a.scope+'/'+str(a.rank),'drivor');check_code();import numpy as np,torch
    from b8s2_model_v1 import native_parts,KEYS,proxy as v1_proxy
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False);s8=W/'1028-drivor_trajectory_selection_batch8/stage2'
    scene=np.load(s8/'cache/native_scene_v1/scene.npy',mmap_mode='r');ego=np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r');meta=read(NV/'resources/DATA.json');records=[]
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
                    order=np.stack([np.random.default_rng(seed(meta['rows'][int(i)]['token']+'|order|'+str(model['seed']),0)).permutation(K) for i in ii]);perm=torch.tensor(order,device='cuda')
                    direct=score(q,mem,e);changed=score(q.gather(1,perm[:,:,None].expand(-1,-1,q.shape[-1])),mem,e);restored=torch.empty_like(changed).scatter_(1,perm,changed)
                    index.extend(ii.tolist());scores.append(direct.cpu().numpy());permuted.append(restored.cpu().numpy());orders.append(order)
            result=npz(BASE/a.scope/f'rank{a.rank:02d}'/(family+'_'+str(model['seed'])+'.npz'),indices=np.array(index),scores=np.concatenate(scores),reordered_scores=np.concatenate(permuted),permutations=np.concatenate(orders))
            records.append(dict(family=family,seed=model['seed'],epoch=epoch,result=result,source_config=model['config'],source_primary=ref(scorer/f'epoch{epoch}/evaluation/TEST/COMPLETE.json')));del query
            atomic(BASE/a.scope/f'rank{a.rank:02d}/LIVE.json',dict(time=stamp(),done=len(records),total=6,seed=model['seed'],family=family))
    atomic(BASE/a.scope/f'rank{a.rank:02d}/COMPLETE.json',dict(status='COMPLETE_CANDIDATE_ORDER_RANK',time=stamp(),rank=a.rank,world=a.world,records=records),True)


def smoke():
    assert __import__('socket').gethostname().startswith('dsw-')
    worker(argparse.Namespace(scope='DSW',rank=0,world=1))
    import numpy as np
    checks=[]
    for r in read(BASE/'DSW/rank00/COMPLETE.json')['records']:
        with np.load(r['result']['path']) as z:
            assert len(z['indices'])==128 and np.isfinite(z['scores']).all() and np.isfinite(z['reordered_scores']).all()
            err=float(abs(z['scores']-z['reordered_scores']).max());assert err<1e-3
            checks.append(dict(family=r['family'],seed=r['seed'],score_error=err,choice_changes=int((z['scores'].argmax(1)!=z['reordered_scores'].argmax(1)).sum())))
    atomic(BASE/'DSW_GATE.json',dict(status='PASS_CANDIDATE_ORDER_DSW',time=stamp(),checks=checks),True);print('CANDIDATE_ORDER_DSW_PASS',flush=True)


def pool():
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=BASE/'FORMAL';folder.mkdir(parents=True,exist_ok=True);children=[]
    for rank,device in enumerate(devices):
        log=(folder/f'worker{rank:02d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',__file__,'worker','--scope','FORMAL','--rank',str(rank),'--world','16'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((p,log))
    for child,log in children:rc=child.wait();log.close();assert rc==0
    atomic(BASE/'POOL_COMPLETE.json',dict(status='COMPLETE_CANDIDATE_ORDER_REAL16_FULL_TEST',time=stamp(),models=6),True)


def report():
    check_code();import numpy as np
    from b13_report import write,table
    from b13_finalize_reports import validate_html
    meta=read(NV/'resources/DATA.json');ids=np.array(meta['indices']['TEST']);rankrows=[read(BASE/f'FORMAL/rank{r:02d}/COMPLETE.json') for r in range(16)];rows=[];checks=[]
    for key in [(f,s) for f in FAMILIES for s in [20261026,20261027,20261028]]:
        selected=[]
        for d in rankrows:
            assert d['world']==16
            r=next(x for x in d['records'] if (x['family'],x['seed'])==key)
            with np.load(r['result']['path']) as z:selected.append({k:z[k].copy() for k in z.files})
        merged={k:np.concatenate([r[k] for r in selected]) for k in selected[0]};where={int(i):j for j,i in enumerate(merged['indices'])};assert len(where)==len(ids);order=np.array([where[int(i)] for i in ids]);s=merged['scores'][order];p=merged['reordered_scores'][order];perms=merged['permutations'][order];assert np.all(np.sort(perms,axis=1)==np.arange(s.shape[1]))
        err=float(abs(s-p).max());assert err<1e-3
        reference=read(r['source_primary']['path'])
        with np.load(reference['result']['path']) as z:
            assert np.array_equal(z['indices'],ids);referr=float(abs(s-z['scores']).max());assert referr<1e-4
            changes=int((s.argmax(1)!=p.argmax(1)).sum());originalchanges=int((s.argmax(1)!=z['choice']).sum())
        cfg=read(r['source_config']['path']);c=s.argmax(1);d=p.argmax(1)
        if key[0]=='RL':
            raw=np.load(cfg['components_path'],mmap_mode='r');a=np.array(raw[ids,c,:,0])*100;b=np.array(raw[ids,d,:,0])*100
        else:
            from b13_v2_policy_math import compose
            proof=read(cfg['feedback']);t=np.array(np.load(proof['arrays']['terms'],mmap_mode='r')[ids]);edge=np.array(np.load(proof['arrays']['edge'],mmap_mode='r')[ids]);previous=np.load(proof['previous']);lookup={int(i):j for j,i in enumerate(ids)};prev=np.array([lookup.get(int(previous[i]),-1) for i in ids]);a=compose(t,edge,prev,c);b=compose(t,edge,prev,d)
        margin=np.sort(s,axis=1)[:,-1]-np.sort(s,axis=1)[:,-2];flipped_margin=float(margin[c!=d].max()) if changes else 0.
        rows.append([key[0],key[1],len(ids),f'{err:.2g}',changes,f'{a.mean():.4f}',f'{b.mean():.4f}',f'{b.mean()-a.mean():+.6f}']);checks.append(dict(family=key[0],seed=key[1],scenes=len(ids),maximum_permutation_score_error=err,maximum_original_score_error=referr,original_choice_changes=originalchanges,permutation_choice_changes=changes,maximum_changed_choice_predicted_margin=flipped_margin,score_delta=float(b.mean()-a.mean())))
    artifact=write('supplement_candidate_order.html','候选顺序会不会充当专家编号？',[
        ('完整TEST的实际核查',table(['分支','seed','场景','最大分数误差','选择变化数','原顺序','随机顺序','真实分差'],rows)+'<p>每场景独立随机排列候选查询，保持场景、车辆状态、模型权重和候选内容不变；评分后映射回原候选列。只核查冻结正式模型，不训练新模型，不按TEST调参。原顺序和随机顺序均由普通模型选择，真实分数来自自身实际候选反馈，IL含整组政策EC。</p>'),
        ('能排除什么，不能排除什么','<p>这一检查针对候选列表的位置通道：若还原后分数一致，说明网络没有依靠“第几个输入就是哪个专家”来改变判断。FP32注意力求和顺序会造成微小舍入；选择变化及其真实分差全部保留，不强制抹平。</p><p>它不证明评分器无法从候选内容识别专家，也不证明能泛化到任何新专家。固定偏移、行为特征和候选间关系仍可能暴露身份；这种内容先验需要候选库迁移实验另行验证。排列不敏感是结构属性，不是PDMS提分证据。</p>'),
        ('计算和来源','<p>DSW先对六个冻结模型各128场景检查，再用实际16卡对全部12146个TEST场景分片。普通输入来自正式A3预测和原生单前视场景记忆；没有在线生成九条或十一条完整原动作轨迹。canonical顺序的同分规则保留；没有用置换结果替换主权重或主报告。</p><details><summary>证据</summary><p>来源、六模型、逐例置换与所有结果位于<code>'+str(BASE)+'</code>。本诊断为低优先级独立共享队列任务，不影响在途训练。</p></details>')],finalizing=True,notice='冻结模型的排列通道诊断；不把等变性当作专家语义或新库泛化的证明。')
    atomic(BASE/'REPORT_DELIVERY.json',dict(status='PASS_CANDIDATE_ORDER_FULL_TEST_REPORT',time=stamp(),report=artifact,checks=checks,HTML_validation=validate_html(artifact['path'])),True);print('CANDIDATE_ORDER_REPORT_PASS',checks,flush=True)


def dispatch():
    tasks=[submit('b13_r172_candidate_order_full16',__file__,['pool'],gpu=16,cpu=96,needs=[need(BASE/'DSW_GATE.json','PASS_CANDIDATE_ORDER_DSW')],priority=650),submit('b13_r172_candidate_order_report',__file__,['report'],cpu=32,needs=[need(BASE/'POOL_COMPLETE.json','COMPLETE_CANDIDATE_ORDER_REAL16_FULL_TEST')],priority=630)]
    atomic(ROOT/'resources/submissions/r172_candidate_order_check.json',dict(time=stamp(),tasks=tasks),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker','pool','report','dispatch']);p.add_argument('--scope',default='FORMAL');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args();worker(a) if a.action=='worker' else globals()[a.action]()
