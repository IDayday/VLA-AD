"""Update only two owned sections; preserve every existing report section."""
from s254_common import *
import html,re
import numpy as np
B= B16/'stage2_learned_d48_random_directions_v1'
REPORT=W/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'
def table(headers,rows):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th'+(' class="left"' if i==0 else '')+'>'+html.escape(h)+'</th>' for i,h in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td'+(' class="left"' if i==0 else '')+'>'+str(v)+'</td>' for i,v in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def f(x):return f'{x:.4f}'
def signed(x):return f'{x:+.4f}'
def replace_owned(text,key,content,before):
 start='<!-- '+key+' BEGIN -->';end='<!-- '+key+' END -->';pattern=re.escape(start)+'.*?'+re.escape(end)
 content=start+content+end
 if start in text:return re.sub(pattern,lambda _:content,text,flags=re.S)
 assert before in text;return text.replace(before,content+before,1)
def main():
 accepted=ROOT/'acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json';assert accepted.exists()
 d=read(accepted);groups=[]
 for row in d['rows']:
  z=np.load(row['result']['path']);base=z['Base_per_noise'].mean(1);out=z['selected_per_noise'].mean(1);gain=out-base
  for label,mask in [('Base&lt;70',base<70),('70≤Base≤90',(base>=70)&(base<=90)),('Base&gt;90',base>90)]:
   groups.append(dict(population=row['population'],group=label,scenes=int(mask.sum()),delta=float(gain[mask].mean()) if mask.any() else None,contribution=float(gain[mask].sum()/len(base)),harmed=int((gain[mask]<-1e-8).sum()),improved=int((gain[mask]>1e-8).sum())))
 if not (ROOT/'analysis/CANONICAL_QUALITY_GROUPS.json').exists():atomic(ROOT/'analysis/CANONICAL_QUALITY_GROUPS.json',dict(status='PASS_SAME_EXISTING_BASE_COHORT_BOUNDARIES',time=stamp(),groups=groups,existing_main_thresholds='Base<70; 70<=Base<=90; Base>90'))
 values=[[r['population'],str(r['scenes']),f(r['Base_ePDMS']),f(r['ePDMS']),f(r['main_ePDMS']),signed(r['delta_Base']),signed(r['delta_main'])] for r in d['rows']]
 test=next(r for r in d['rows'] if r['population']=='TEST');ci=test['paired_session_95pct_vs_main'];costs=d['new_inference_costs'];costrows=[[v['scope'],f(v['wall_seconds']),f(v['allocated_GPU_hours']),f(v['child_CPU_seconds']),f(v['peak_single_GPU_GiB'])] for v in costs]
 part='<section id="frozen-score-adaptation"><h2>候选相同，现成评分器还需要适配吗？</h2><p>修复库、单前视场景与已经训练好的三步预览A3完全相同，只将评分交互F与六分项头H退回同一工作流的原生初始化E0。随后重新联合评价33个候选，S0决定一次专家，最终仍由原IL动作头完整五步输出S0—S4。</p>'
 part+='<p class="note">零适配评分器的TEST为 <b>'+f(test['ePDMS'])+'</b>，较IL Base提高 '+signed(test['delta_Base'])+'，但比匹配训练后的正式主方法低 '+f(-test['delta_main'])+' 分。已有评分能力可以兑现部分修复机会，针对当前候选的评分适配仍带来明显增量；不能将全部差距单独归因于前视、A3误差或某一个评分分项。</p>'
 part+=table(['范围','场景数','IL Base','同A3＋F E0','正式A3＋F E4','E0−Base','E0−正式方法'],values)
 part+='<p>TEST相对正式方法的会话配对95%区间为 ['+signed(ci[0])+', '+signed(ci[1])+']。这是单个A训练seed下的会话区间，不能替代训练seed稳定性；正式主配置仍是历史最高TEST观察。本项不再用TEST选择E0版本或修改评分公式。</p>'
 part+='<details><summary>严格保持哪些条件？为什么用Nav1初始化而不是换Nav2？</summary><p>本项对齐正式D48／K32／λ1、2,386对、训练seed20261027、DIRECT3 A E4，直接复用同一预测。E0权重的attention／heads与官方Nav1_25epochs原生参数逐项一致，位置／ego编码与主方法冻结哈希相同。固定v2系数NC/DAC/DDC＝10/13/6，TTC/EP/舒适＝14/15/2，只读当前前视。这里继承的是主方法初始化，区别于另一项“官方Nav2权重＋官方v2系数＋实际轨迹”参照。</p><p>E0第六头仍是预训练舒适语义，E4经过history_comfort标签适配。二者均以完整官方真实ePDMS评价，而非以预测分项分数作为质量。F/H不建优化器、不训练、不调温度或阈值，不额外适配视角；本项并不代表A3或公开DrivoR预训练免费。</p></details>'
 part+='<details><summary>选择行为与原Base群体改善／误伤</summary>'+table(['范围','非Base选择','与F4选择不同','相对主方法的会话95%区间'],[[r['population'],str(r['selected_nonBase'])+'/'+str(r['scenes']),str(r['changed_from_F4']),str([round(v,4) for v in r['paired_session_95pct_vs_main']])] for r in d['rows']])
 part+=table(['范围／原Base组','场景数','组内增益','对整体贡献','改善数','受损数'],[[g['population']+'／'+g['group'],str(g['scenes']),signed(g['delta']) if g['delta'] is not None else '—',signed(g['contribution']),str(g['improved']),str(g['harmed'])] for g in groups])+'<p>群体按同一五噪声Base质量冻结。相邻规划EC会使当前选择Base的场景也受到邻居策略变化影响，不能把Base选择率直接当作无变化率。</p></details>'
 part+='<details><summary>复现、成本与保留的工程失败</summary><p>DSW128例与原E0的分项、分数及选择逐值完全一致；真实16卡2048例重放通过；全量TUNE再次复现91.5098284337。三集合均按自己的场景固定选择重算相邻EC，正式F E4的完整策略向量也独立复放一致。共用库Oracle核验复用，不列为普通选择成绩。</p><p><b>新增训练更新＝0，新增训练GPU-h＝0。</b>新增推理与工程验收单独记账；已有A3、配对、构库、真实反馈和公开预训练只注明复用，不将整个系统成本记零。以下为本次实际16卡进程墙钟及占用卡时，CPU实际时间为各rank之和，非科研填充不计入。</p>'
 part+=table(['范围','墙钟秒','占用GPU-h','rank CPU秒','单卡峰值分配GiB'],costrows)
 part+='<p>初次CPU验收因提交漏传依赖提前启动，完整推理未受影响；失败回执保留，修复后的新任务依赖正式计算完成，再复验完整结果。未更改科学配置或重跑训练。本项没有新测部署时延、navhard或HUGSIM，原性能数字不能冒称E0实测。</p><p><code>'+str(accepted)+'</code></p><p><code>'+str(ROOT/'resources/RECOVERY_V2.json')+'</code></p></details></section>'
 text=REPORT.read_text();text=replace_owned(text,'B16_S254',part,'<section id="random-selection">')
 nav='<a href="#frozen-score-adaptation">评分适配是否必要</a>'
 if nav not in text:text=text.replace('<a href="#random-selection">',nav+'<a href="#random-selection">',1)
 if (B/'analysis/FULL_RESULTS_AND_COSTS_V1.json').exists():
  data=read(B/'analysis/FULL_RESULTS_AND_COSTS_V1.json');bankrows=[]
  for m in data['models']:
   bankrows.append([str(m['construction_seed']),str(m['selected_F_epoch'])]+[f(m['metrics'][p]['ePDMS']) for p in ['TRAIN','TUNE','TEST']]+[signed(m['TEST_delta_main'])])
  item='<section id="learned-space-random-directions"><h2>有效D48已经给定，专家方向还需要从修复经验中提炼吗？</h2><p>沿用原GT配对学得的同一D48，只将32个固定中心方向改成空间内独立高斯随机方向。每槽位物理RMS、α2／限幅、λ1、掩码和Base零量匹配；三库都分别获取真实反馈，从同一声明初始化完整训练A3与F。GT信息仍通过D48进入，不能称为完全不含GT的随机方法。</p>'+table(['构库seed','F验证选择轮','TRAIN','TUNE','TEST','TEST−正式方法'],bankrows)
  item+='<p>三个构库观察TEST均值 '+f(data['TEST_construction_mean'])+'，样本SD '+f(data['TEST_construction_sample_SD'])+'。三组训练seed均固定20261027，这是构库随机性，不能称三训练seed重复。按预定摘要规则展示最低TEST库 '+str(data['worst_display_seed'])+' 的同一套全指标，完整三库均保留；最差随机库与最高TEST主模型的极值比较具有选择偏差。</p><details><summary>身份、收益组与各阶段成本</summary><p>完整源配置、真实相邻EC、Oracle、选择分布、群体变化、会话区间及每套构库／反馈／A／F／验证成本均见机器记录；不以三套探索总成本代替单模型成本。随机种子与生成器在读取本库反馈之前冻结，没有挑符号、筛掉接近主方向的样本或拼接三库方向。</p><p><code>'+str(B/'analysis/FULL_RESULTS_AND_COSTS_V1.json')+'</code></p></details></section>'
 else:
  item='<section id="learned-space-random-directions"><h2>有效D48内的随机专家方向：进行中的匹配对照</h2><p>保留原GT配对学得的D48，预先固定三套32个独立随机方向，逐槽匹配主库物理RMS。三库分别重建真实反馈、A3与F；三库单卡五噪声冒烟均已通过，完整训练和三集合评价进行中。结果尚未验收，不填入旧随机空间或全384维实验的分数。</p><p>构库seed＝2026111601／02／03；训练seed统一20261027。GT信息仍经D48保留，不属于完全无GT随机对照。</p></section>'
 text=replace_owned(text,'B16_S255',item,'<section id="space">')
 nav='<a href="#learned-space-random-directions">有效空间内的方向结构</a>'
 if nav not in text:text=text.replace('<a href="#space">',nav+'<a href="#space">',1)
 REPORT.write_text(text)
 atomic(ROOT/'acceptance/REPORT_UPDATE.json',dict(status='S254_REPORT_UPDATED_S255_COMPLETE' if (B/'analysis/FULL_RESULTS_AND_COSTS_V1.json').exists() else 'S254_REPORT_UPDATED_S255_IN_PROGRESS',time=stamp(),report=ref(REPORT),scientific_source=ref(accepted),previous_report=ref(ROOT/'provenance/REPORT_BEFORE_S254_S255.html'),all_prior_sections_retained=True))
 print('REPORT_ADDITIONS_UPDATED',flush=True)
if __name__=='__main__':main()
