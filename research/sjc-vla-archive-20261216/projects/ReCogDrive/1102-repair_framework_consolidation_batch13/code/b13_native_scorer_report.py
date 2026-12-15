"""Independent ordinary policy checks and reports for unadapted scorer transfer."""
from b13_common import *
import argparse
from b13_native_scorer_control import BASE,FAMILIES


def report(a):
    check_code();import numpy as np
    from b13_report import write,table
    from b13_finalize_reports import validate_html
    family=a.family;contract=read(BASE/family/'CONFIG.json');gate=read(BASE/family/'formal_GATE.json')
    assert gate['status']=='PASS_NATIVE_SCORER_TRANSFER_FULL_ORDINARY'
    assert read(BASE/family/'real16_GATE.json')['status']=='PASS_NATIVE_SCORER_TRANSFER_real16'
    meta=read(NV/'resources/DATA.json');summary=[];seed_rows=[];paired=[];checks=[]
    for pop in ['TRAIN','TUNE','TEST']:
        own=[];core=[];base=[]
        for m in contract['models']:
            row=next(r for r in gate['results'] if r['seed']==m['seed'] and r['population']==pop)
            assert row['ordinary'] and row['fixed_choice_S0_S4']
            assert ref(row['result']['path'])==row['result']
            wf=Path(m['workflow']);scorer=wf/'scorers'/m['name']/'formal'
            epoch=read(scorer/'SELECTION.json')['epoch'];reference=read(scorer/f'epoch{epoch}/evaluation'/pop/'COMPLETE.json')
            assert row['scenes']==len(meta['indices'][pop])
            with np.load(row['result']['path']) as z,np.load(reference['result']['path']) as original:
                indices=z['indices'];assert len(indices)==len(np.unique(indices))
                lookup={int(i):j for j,i in enumerate(original['indices'])};order=np.array([lookup[int(i)] for i in indices])
                current=z['selected_per_noise'].mean(1);baseline=z['Base_per_noise'].mean(1)
                primary=original['selected_per_noise'][order].mean(1)
                assert z['choice'].shape==indices.shape and np.array_equal(z['choice'],z['scores'].argmax(1))
                assert z['selected_per_noise'].shape==(len(indices),5) and np.isfinite(z['selected_per_noise']).all()
                assert abs(current.mean()-row['score'])<1e-9
                assert abs(baseline.mean()-row['Base'])<1e-9
                if family=='IL':
                    from b13_v2_policy_math import compose
                    cfg=read(m['config']['path']);proof=read(cfg['feedback']);paths=proof['arrays']
                    terms=np.load(paths['terms'],mmap_mode='r');edge=np.load(paths['edge'],mmap_mode='r');previous=np.load(proof['previous'])
                    lookup2={int(i):j for j,i in enumerate(indices)};prev=np.array([lookup2.get(int(previous[i]),-1) for i in indices])
                    actual=compose(np.array(terms[indices]),np.array(edge[indices]),prev,z['choice'])
                else:
                    cfg=read(m['config']['path']);raw=np.load(cfg['components_path'],mmap_mode='r')
                    actual=np.array(raw[indices,z['choice'],:,0])*100
                assert np.max(abs(actual-z['selected_per_noise']))<1e-9
                own.append(current.copy());core.append(primary.copy());base.append(baseline.copy())
            seed_rows.append([m['seed'],pop,'0 / 不适配',f'{current.mean():.4f}',epoch,f'{primary.mean():.4f}',f'{current.mean()-primary.mean():+.4f}'])
            checks.append(dict(seed=m['seed'],population=pop,scenes=len(indices),ordinary_score_recomputed=True,
                physical_feedback_replayed=True,source_primary=ref(scorer/f'epoch{epoch}/evaluation'/pop/'COMPLETE.json')))
        own=np.array(own);core=np.array(core);base=np.array(base)
        assert np.max(abs(base-base[:1]))<1e-9
        summary.append([pop,len(indices),f'{base.mean():.4f}',f'{own.mean():.4f}',f'{own.mean(1).std(ddof=1):.4f}',
            f'{core.mean():.4f}',f'{own.mean()-base.mean():+.4f}',f'{own.mean()-core.mean():+.4f}'])
        if pop=='TEST':
            target=90.57777609926552 if family=='IL' else 92.40739184664649
            assert abs(core.mean()-target)<1e-9
            difference=(own-core).mean(0);sessions=np.array([meta['rows'][int(i)]['session'] for i in indices])
            names,inverse=np.unique(sessions,return_inverse=True);counts=np.bincount(inverse);sums=np.bincount(inverse,weights=difference)
            draws=np.random.default_rng(2026110604).integers(len(names),size=(5000,len(names)))
            interval=np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist()
            comparison=dict(mean=float(difference.mean()),session95CI=interval,ordinary_mean=float(own.mean()),formal_mean=float(core.mean()),
                Base=float(base.mean()),training_seed_SD=float(own.mean(1).std(ddof=1)),sessions=len(names))
    metric='ePDMS' if family=='IL' else 'PDMS';core_name='IL／v2 K10／λ1.5' if family=='IL' else 'RL／v1.1 原生D48／K8／λ1.5'
    document=write('supplement_'+family.lower()+'_native_scorer_transfer.html',core_name+'：直接迁移评分器够不够？',[
        ('完整普通结果',table(['范围','场景','Base','不适配F/H','seed SD','正式完整适配','ΔBase','Δ正式方法'],summary)
            +f'<p>TEST三seed平均{metric}为{comparison["ordinary_mean"]:.4f}，对正式主方法差{comparison["mean"]:+.4f}，5000次采集会话配对区间[{interval[0]:+.4f}, {interval[1]:+.4f}]。这是普通模型选择，不是Oracle；没有重新选主方法。</p>'),
        ('只去掉什么',table(['模块','说明'],[
            ['正式专家库、力度和Base','完全保留；不换E1、不用CEM'],
            ['三步辅助行为模型A3','使用原正式三个训练seed的已验收权重/预测，输入和上游训练完全不变'],
            ['前视场景与轨迹位置编码','完全保留原生DrivoR及原缓存身份'],
            ['评分注意力F和六分项头H','固定在官方原生初始化epoch0；去掉当前候选真实反馈上的F/H适配'],
            ['分数组合与决策','沿用该指标固定公式；全候选联合比较，S0决定一次并固定S0—S4']])
            +'<p>本项评价的是辅助模型预测的行为摘要，未把九条或十一条原动作头真实轨迹作为在线输入。原F/H的epoch0已有完整TUNE回执，本项首先数值复现它，再补完整TRAIN/TEST。不引入温度、阈值、TEST校准或新的监督配方。</p>'),
        ('种子与工程一致性',table(['A3 seed','范围','F/H轮次','不适配成绩','正式选轮','正式成绩','差值'],seed_rows)
            +'<p>训练种子差异来自原已训练A3；三seed均值不是集成。由于上游没有变化，精确复用它的权重和缓存，避免重新做相同训练。DSW单卡与真实16卡先核对原TUNE分数/选择，完整TUNE也再次逐例检查；任务通过共享队列低优先级填依赖空档，不改全局调度。</p>'),
        ('解释边界','<p>它区分了“直接迁移原生评分模块”和“让评分模块适应当前内部修复候选反馈”。适配可能同时应对单前视场景、辅助预测误差、候选分布和目标指标，不能把全部差值只归于其中一个因素。原生DrivoR仍有其预训练成本；本项没有主张评分器是随机初始化，也没有测量新部署时延。它不是GT配对、聚类或D48的单因素证据；这些前端结论仍应由匹配构库消融支持。</p>'
            +('<p>v2仍只用原六分项和固定聚合系数；适配组用history_comfort作为六头中的舒适标签，原生未适配头仍保留其原预训练语义，这也是目标适配差异的一部分。普通成绩由实际整组选择重算相邻EC，不把固定Base邻居条件分当最终成绩。</p>' if family=='IL' else '')
            +'<details><summary>来源与复核</summary><p>所有配置、epoch0来源、完整分片、DSW/16卡与逐例验收记录保存在<code>'+str(BASE/family)+'</code>。TUNE/TEST历史均已被研究，不能称全新盲测。本项预先冻结不适配规则，未按TEST选择新阈值或配置。</p></details>')],
        finalizing=True,notice='正式核心工作流选择模块的粗粒度消融；原始专家与A3完全不变。')
    atomic(BASE/family/'REPORT_DELIVERY.json',dict(status='PASS_NATIVE_SCORER_TRANSFER_INDEPENDENT_REPORT',time=stamp(),family=family,
        report=document,ordinary=ref(BASE/family/'formal_GATE.json'),DSW=ref(BASE/family/'DSW_GATE.json'),
        real16=ref(BASE/family/'real16_GATE.json'),TEST_comparison=comparison,checks=checks,
        HTML_validation=validate_html(document['path']),source=ref(__file__)),True)
    print('NATIVE_SCORER_TRANSFER_REPORT_ACCEPTED',family,comparison,flush=True)


def dispatch(a):
    check_code();tasks=[]
    for family in FAMILIES:
        tasks.append(submit('b13_native_score_'+family.lower()+'_report',Path(__file__).resolve(),['report','--family',family],cpu=32,
            needs=[need(BASE/family/'formal_GATE.json','PASS_NATIVE_SCORER_TRANSFER_FULL_ORDINARY')],priority=400))
    atomic(ROOT/'resources/submissions/native_scorer_transfer_reports_v1.json',dict(time=stamp(),tasks=tasks),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['report','dispatch']);p.add_argument('--family',choices=FAMILIES)
    a=p.parse_args();globals()[a.action](a)
