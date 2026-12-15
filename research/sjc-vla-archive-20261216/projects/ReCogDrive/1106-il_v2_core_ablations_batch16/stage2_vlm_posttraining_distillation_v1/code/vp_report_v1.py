"""Stage all18 scientifically accepted models beside the prior head-only controls."""
from vp_common_v2 import *
import html,base64
def table(headers,rows,left=()):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th class="left">{html.escape(str(x))}</th>' if j in left else f'<th>{html.escape(str(x))}</th>' for j,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td class="left">{html.escape(str(x))}</td>' if j in left else f'<td>{html.escape(str(x))}</td>' for j,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def main():
    setup('report');import numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    records=[]
    for i in range(226,244):
        p=ROOT/'acceptance'/f'S{i}_FULL_V1.json';d=read(p);assert d['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
        cfg=read(ROOT/'configs'/f'S{i}.json');selection=read(ROOT/'selection'/f'S{i}'/'BEST_TUNE.json');records.append(dict(cfg=cfg,acceptance=d,selection=selection,source=ref(p)))
    rows=[];budget=[];fig,axes=plt.subplots(3,3,figsize=(14,10),sharex=False,sharey=False)
    families=list(dict.fromkeys(x['cfg']['family'] for x in records))
    for record in records:
        cfg=record['cfg'];d=record['acceptance'];pops=d['populations'];curve=record['selection']['rows'];ax=axes.flat[families.index(cfg['family'])]
        ax.plot([x['segment']+1 for x in curve],[x['ePDMS'] for x in curve],marker='o',label=cfg['sampling']);ax.set_title(cfg['family']);ax.set_xlabel('Training segment');ax.set_ylabel('Full TUNE ePDMS');ax.grid(alpha=.2)
        training=read(ROOT/'runs'/cfg['id']/'formal'/f"segment{record['selection']['best']['segment']:02d}/COMPLETE.json")
        scope='语言全参＋接口' if cfg['language_scope']=='FULL' else '语言LoRA＋接口'+('＋动作头' if cfg['joint_head'] else '')
        test=pops['TEST']['ePDMS'];rows.append([cfg['id'],cfg['name'],scope,cfg['kind'],f"{pops['TRAIN']['ePDMS']:.4f}",f"{pops['TUNE']['ePDMS']:.4f}",f'{test:.4f}',f'{test-86.30030967784087:+.4f}',f'{test-91.03649903172263:+.4f}'])
        budget.append([cfg['id'],cfg['sampling'],len(curve),record['selection']['best']['segment']+1,training['completed_updates'],cfg['global_batch'],str(ROOT/'runs'/cfg['id'])])
    for ax in axes.flat:ax.legend()
    fig.tight_layout();out=ROOT/'analysis/report';out.mkdir(parents=True,exist_ok=True);image=out/'VLM_ALL18_TUNE.png';assert not image.exists();fig.savefig(image,dpi=170);plt.close(fig)
    best=max(records,key=lambda x:x['acceptance']['populations']['TEST']['ePDMS'])
    section='<section id="vlm-posttraining"><h2>常规后训练与教师蒸馏：更新上游表征能否兑现修复？</h2>'
    section+='<p>继动作头与接口投影后训练后，再比较语言骨干更新、上下游联合更新，以及当前K32修复教师的H／T／HT蒸馏。九种方案均做自然采样和困难池50%＋自然回放50%，共18组。所有组独立从同一官方IL出发，仅按完整TUNE选检查点；这里没有在线修复选择。首轮为单训练seed20261027、五评价噪声S0—S4。</p>'
    section+=table(['编号','方案／数据','更新范围','监督','TRAIN','TUNE','TEST','相对IL','相对主方法'],rows,left=(1,2))
    section+='<p>主方法91.0365来自已冻结的历史TEST最高观察；上述检查点由TUNE选择，选择来源不同。H／T／HT使用事后真实反馈形成的修复教师，拥有额外离线监督，普通SFT仅使用原GT，DiffGRPO使用当前策略真实奖励；不能把这些差异解释成严格等信息或等总计算比较。</p>'
    section+='<figure><img alt="18组完整TUNE曲线：两种采样贯穿九种训练方案" src="data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode()+'"><figcaption>每个点均为完整17,475例、S0—S4官方v2评价；横轴为训练分段，同图中不同目标的分段更新数可能不同，不表示等GPU预算。</figcaption></figure>'
    section+='<details><summary>展开：训练量、参数范围、配比与验收来源</summary>'
    section+=table(['编号','数据','完成分段','选中分段','所选累计更新','有效batch','运行来源'],budget,left=(6,))
    section+='<p>困难池由原IL TRAIN的S0 ePDMS＜70定义，共3,926例；回放从全量真实TRAIN抽取，可能再次抽中困难场景。LoRA覆盖所有语言层Q/K/V/O及MLP、rank32／alpha64／dropout0；全参组更新语言Transformer block与末端Norm，视觉、连接和文本嵌入均冻结。动作头冻结组保留对输入的梯度；RL参考固定为原IL的VLM表征及原头。</p>'
    section+='<p>冻结视觉到语言输入的缓存经原图前向与训练梯度逐值验证，未缓存可训练语言骨干输出。HT权重只用32例TRAIN全参数梯度定标。各组充分训练后按TUNE选择，E0回退、条件延长／诊断／训练重复、因果前缀可达性及部署成本按相应接受记录独立解释；不以MSE代替真实ePDMS，也不以本组负结果推广为所有参数学习无效。</p>'
    section+='<pre>'+html.escape(str(ROOT/'CURRENT_HANDOFF.md'))+'\n'+html.escape(str(ROOT/'acceptance'))+'</pre></details></section>'
    prior=read(ROOT/'source_audit/prior_accepted_report/SOURCE.json');old=Path(ROOT/'source_audit/prior_accepted_report/ablation_comprehensive.html').read_text();assert hashlib.sha256(old.encode()).hexdigest()==prior['sha256']
    target=Path(prior['path']);assert sha(target)==prior['sha256'],'Current report changed elsewhere; merge it explicitly before promotion'
    assert old.count('<section id="cost">')==1 and 'id="vlm-posttraining"' not in old
    new=old.replace('<section id="cost">',section+'<section id="cost">',1).replace('<a href="#native-posttraining">常规参数后训练对照</a>','<a href="#native-posttraining">动作头后训练对照</a><a href="#vlm-posttraining">VLM后训练与教师蒸馏</a>',1)
    staged=out/'ablation_comprehensive_with_VLM.html';assert not staged.exists();staged.write_text(new)
    save(ROOT/'analysis/ALL18_RESULTS_V1.json',dict(records=records,best_observed_TEST=best['cfg']['id'],not_a_TEST_selected_family_representative=True))
    save(ROOT/'acceptance/VLM_REPORT_STAGED_V1.json',dict(status='STAGED_ALL18_FOR_INDEPENDENT_REVIEW',report=ref(staged),figure=ref(image),prior=prior,source_records=[r['source'] for r in records],visual_review_and_diagnostic_cost_acceptance_still_required=True))
    print('VLM_REPORT_STAGED_NOT_PROMOTED',flush=True)
if __name__=='__main__':main()
