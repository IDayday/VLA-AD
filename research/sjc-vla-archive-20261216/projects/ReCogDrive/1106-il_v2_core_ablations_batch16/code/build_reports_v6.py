"""Four connected Chinese research reports, with explicit evidence and scope."""
from pathlib import Path
import json,hashlib,html,argparse,datetime
R=Path(__file__).resolve().parents[1];OUT=R.parent/'doc/work-output/1106-il_v2_core_ablations_batch16'
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def h(x):return html.escape(str(x))
def fmt(x):return '—' if x is None else f'{x:.4f}'
def diff(x):return '—' if x is None else f'{x:+.4f}'
STYLE='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f2f5f8;color:#193047;font:15px/1.75 system-ui,-apple-system,"Microsoft Yahei",sans-serif}nav{position:fixed;left:0;top:0;bottom:0;width:224px;padding:28px 18px;background:#102a43;color:white}nav a{display:block;color:#c6d9ea;text-decoration:none;margin:14px 0;font-size:14px}main{max-width:1330px;margin:0 24px 0 248px;padding:36px 0 70px}h1{font-size:30px;line-height:1.35}h2{font-size:22px;margin-top:36px}h3{font-size:17px}section,.card{background:white;padding:24px;margin:20px 0;border:1px solid #dce5ed;border-radius:10px}.note{padding:15px 18px;background:#e9f1f9;border-left:4px solid #426f98}.pending{background:#fff5dc;border-left:4px solid #d49f36;padding:15px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:center;vertical-align:middle;padding:10px 8px;border-bottom:1px solid #e0e8ef}th{background:#edf3f8;color:#23445f;white-space:nowrap}th:first-child,td:first-child{text-align:left}tr.main{background:#eaf5ee;font-weight:600}details{border:1px solid #dce5ed;border-radius:7px;margin:15px 0;padding:12px 16px}summary{cursor:pointer;font-weight:600}code{word-break:break-all;font-size:12px}.muted{color:#63798b;font-size:13px}.tablebox{overflow-x:auto}.flow{display:flex;flex-wrap:wrap;align-items:center;gap:9px}.flow b{padding:12px;background:#eaf1f8;border-radius:6px}.flow span{color:#426f98}.metric{font-size:27px;font-weight:bold;color:#276043}a{color:#225e91}footer{color:#64798b;margin-top:30px}@media(max-width:960px){nav{position:relative;width:100%;display:flex;flex-wrap:wrap;gap:12px;padding:12px}nav a{margin:0}main{margin:0 12px;padding-top:18px}h1{font-size:24px}section{padding:16px}}'''

def main(strict=False):
 OUT.mkdir(parents=True,exist_ok=True);freeze=R/'resources/NEW_BASELINE.json';base=read(freeze) if freeze.exists() else None;graph=read(R/'resources/LIBRARY_TASK_GRAPH_EXTENDED_V2.json') if (R/'resources/LIBRARY_TASK_GRAPH_EXTENDED_V2.json').exists() else dict(models=[]);models=[]
 for m in graph['models']:
  cfg=read(m['config']['path']);p=R/'accepted'/(cfg['name']+'.json')
  if p.exists():models.append(dict(m,result=read(p),receipt=ref(p)))
 a6path=R/'configs/NEW/A6_DIRECT.json'
 if a6path.exists():
  c=read(a6path);p=R/'accepted'/(c['name']+'.json')
  if p.exists():models.append(dict(kind='A6_DIRECT',variant='直接候选读出',result=read(p),receipt=ref(p)))
 native=read(R/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json') if (R/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json').exists() else None
 newcost=R/'deployment_amended_v1/OFFICIAL_NAV2_ACTUAL_K32/ACCEPTANCE.json'
 cost=dict(status='PASS_B16_NATIVE_A7_RAW_PERFORMANCE',rows=[dict(summary=read(newcost)['record'])],source=ref(newcost)) if newcost.exists() else None
 if strict:assert base and len(models)==22 and native and native['status']=='PASS_B16_OFFICIAL_NAV2_FULL_ORDINARY_REFERENCE' and cost and cost['status']=='PASS_B16_NATIVE_A7_RAW_PERFORMANCE';assert read(R/'figures_d4_v3/COMPLETE.json')['status']=='COMPLETE_B16_STANDALONE_SCIENTIFIC_FIGURES'
 mainmetrics={};oracle={}
 if base:
  fb=read(base['feedback']['path']);oracle={r['population']:r['Oracle_ePDMS'] for r in fb['rows']}
  for pop in ['TRAIN','TUNE','TEST']:
   p=Path(base['scorer']['path']).parent/f'evaluation/{pop}/COMPLETE.json'
   if p.exists():mainmetrics[pop]=read(p)
  if strict:assert len(mainmetrics)==3
 titlebase='新主配置待冻结' if not base else f'IL/v2 · D48/K32 · λ{base["dose"]} · seed {base["seed"]}/E{base["epoch"]}'
 def row(label,metrics,orc=None,baseline=False):
  cells=[h(label)]+[fmt(metrics.get(pop,{}).get('ePDMS')) for pop in ['TRAIN','TUNE','TEST']];t=metrics.get('TEST',{});cells += [diff(t.get('delta')),diff(t['ePDMS']-base['TEST']) if base and 'ePDMS' in t else '—',fmt(orc)]
  return '<tr'+(' class="main"' if baseline else '')+'>'+''.join('<td>'+v+'</td>' for v in cells)+'</tr>'
 def pretty(m):
  names={'A1_SHUFFLE':'跨会话打乱配对','A3_RANDOM_GROUP':'大小匹配随机分组','A4_RANDOM384':'全384维随机偏置','A6_DIRECT':'直接候选读出'};kind=m['kind']
  if kind=='A2_DIMENSION':return '全384维（不投影）' if m['dimension']==384 else f'差分D{m["dimension"]}'
  if kind=='A5_K':return f'K{m["K"]}（Base＋{m["K"]}专家）'
  return names.get(kind,m['variant'])+((' · 构库'+str(m['construction_seed']-2026111600)) if m.get('construction_seed') else '')
 def table(items,include_main=True):
  lines=[]
  if include_main:lines.append(row('新主配置',mainmetrics,oracle.get('TEST'),True))
  for m in items:
   d=m['result'];o=next(x['Oracle_ePDMS'] for x in d['Oracle'] if x['population']=='TEST');label=pretty(m);lines.append(row(label,d['population_metrics'],o))
  if not items:lines.append('<tr><td colspan="7">尚无已独立验收的正式消融结果；工程冒烟不计入成绩。</td></tr>')
  return '<div class="tablebox"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ['配置','TRAIN','TUNE','TEST','TEST−Base','TEST−新主配置','TEST Oracle'])+'</tr></thead><tbody>'+''.join(lines)+'</tbody></table></div>'
 def evidence(items):
  return '<details><summary>来源与可复核记录</summary>'+''.join('<p><code>'+h(m['receipt']['path'])+'</code><br><span class="muted">SHA256 '+h(m['receipt']['sha256'])+'</span></p>' for m in items)+'</details>'
 def bars(items):
  if not items or not base:return ''
  values=[m['result']['population_metrics']['TEST']['ePDMS']-base['TEST'] for m in items];limit=max(.05,max(abs(v) for v in values));height=45+len(items)*40;out=[f'<svg viewBox="0 0 1000 {height}" role="img" aria-label="普通TEST相对冻结新主配置的差值"><line x1="600" y1="15" x2="600" y2="{height-10}" stroke="#647c8c"/>']
  for j,(m,v) in enumerate(zip(items,values)):
   y=25+j*40;width=330*abs(v)/limit;x=600 if v>=0 else 600-width;color='#3e8a72' if v>=0 else '#b57868';out.append(f'<text x="5" y="{y+16}" font-size="14">{h(pretty(m))}</text><rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="22" fill="{color}" rx="3"/><text x="{(x+width+8) if v>=0 else x-65:.2f}" y="{y+16}" font-size="13">{v:+.3f}</text>')
  return ''.join(out)+'</svg><p class="muted">零线为冻结的新主配置；三随机构库结果全部绘出。每个点仅一个匹配训练seed，不将点间差异都解释为确定的因果效应。</p>'
 protocol='''<p>真实TRAIN 85,813例、TUNE 17,475例、TEST 12,146例。三步辅助只训练共同的32,768个真实TRAIN教师场景；选择器使用完整真实TRAIN，每轮曝光85,813例，共4轮、全局批量64。各消融使用新主配置同一个训练种子、相同初始化和预算；不代表三训练种子的稳定性比较。</p><p>普通模型只凭S0可见信息选一个专家，固定沿用S0—S4。报告五噪声均分；不是逐噪声择优，也不是用五噪声预测分预先选专家。官方v2相邻帧EC按实际联合策略重新计算；Oracle为同样固定场景专家、五噪声及EC联合约束下的特权上限，不能用独立候选分数相加代替。</p><p>新主配置在冻结时由用户明确要求的全部普通IL/v2单阶段TEST最高观察确定；消融内部仍用完整TUNE选epoch。TEST历史上已反复研究，不能称全新独立基准。随机三库的最低普通TEST用于指定展示，但全部三库保留；最低观察具有极端挑选偏差，不能代替均值或稳定性证据。</p>'''
 flow='<div class="flow"><b>同场景GT优化配对</b><span>→</span><b>配对差分空间</b><span>→</span><b>方向分组与专家</b><span>→</span><b>三步辅助行为摘要</b><span>→</span><b>前视联合选择</b><span>→</span><b>一次原动作头</b></div>'
 front=''
 for kind,name,meaning in [('A1_SHUFFLE','同场景配对','交换教师端点，保持两侧样本边际不变；重新拟合子空间和方向专家，因此比较整套配对机制。'),('A3_RANDOM_GROUP','方向分组','正确配对与D48不变，随机32组严格匹配原簇人数。'),('A4_RANDOM384','修复方向来源','独立384维随机固定偏置，匹配物理幅度/cap；本次主库同样全部固定中心，算子结构较匹配。')]:
  take=[m for m in models if m['kind']==kind];worst=min(take,key=lambda x:x['result']['population_metrics']['TEST']['ePDMS']) if take else None;front+='<section id="'+kind+'"><h2>'+name+'</h2><p>'+meaning+'</p>'+table([worst] if worst else [])+'<details><summary>三个预先固定构库seed的完整结果</summary>'+table(take,False)+'</details><p class="muted">构库seed 2026111601／02／03，各自重新取得反馈并训练。展示最低普通TEST仅遵照指定口径；结论需同时考察三库范围与Oracle。</p>'+evidence(take)+'</section>'
 dims=[m for m in models if m['kind']=='A2_DIMENSION'];ks=[m for m in models if m['kind']=='A5_K'];struct='<section id="dims"><h2>维度：改变投影，保持原分组</h2><p>D4／8／12／16／24／48／96／192采用同一次原定义SVD的嵌套空间；D384取消投影。相同配对、全384维簇成员、固定中心算子、幅度、掩码和整体力度，均不重新调参数。D48精确复用新主配置。</p>'+table(dims)+evidence(dims)+'<p>如果不同空间的实际修复方向很接近，成绩接近只能说明这项具体改动较小；不能推广成高维条件修复器不存在过拟合。</p></section><section id="K"><h2>数量：K1／4／8／16／32</h2><p>同一D48、同一配对及固定中心算子族，K32复用主配置。K8只是一条K控制变量曲线，不是已取消的旧K8独立路线。相同场景曝光不等于相同计算量：候选数量随K变化。</p>'+table(ks)+evidence(ks)+'<details><summary>复用与可选对照</summary><p>任何历史缓存须在全部物理偏置、Base/head、输入、噪声与训练身份相同后复用；选择器仍按匹配预算训练。可选的强K1条件MLP尚未作为本批必做项开启，不纳入基础固定中心K曲线。</p></details></section>'
 selection='<section id="A6"><h2>三步行为映射，还是直接读出？</h2><p>候选与Oracle保持不变；A6用共享的两块注意力读出、宽度256、8个查询直接预测行为摘要，零辅助去噪。从随机声明初始化训练，再重新训练联合选择器。它与原生三步辅助的容量、初始化和学习率均有差异，这是整体行为编码方案对照，不能把全部差异归因于“少了三步”。</p>'+table([m for m in models if m['kind']=='A6_DIRECT'])+'</section><section id="A7"><h2>实际轨迹＋官方Nav2零适配参照</h2><p>采用官方Nav2_10epochs检查点及其原生四相机视觉、轨迹编码、注意力和六分项评分头。NC／DAC／DDC系数10／13／6，TTC／进度／舒适系数14／15／2；不做前视适配、训练或校准。直接评价本工作流的33条S0实际候选，选中的专家固定用于S0—S4，真实质量由完整官方ePDMS独立计算。</p>'
 if native:selection+='<div class="tablebox"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ['配置','TRAIN','TUNE','TEST','TEST−Base','TEST−新主配置','TEST Oracle'])+'</tr></thead><tbody>'+row('官方Nav2实际轨迹评分',native['population_metrics'],oracle.get('TEST'))+'</tbody></table></div>'
 else:selection+='<p class="pending">官方Nav2正式对照待全量接受；旧Nav1混合迁移不代替本项。</p>'
 selection+='''<p>这一参照同时改变候选材料、评分权重和可见视野，不能把分差全部归为“内部表征或实际轨迹哪个更好”。官方六分项预测及排序系数只是选择代理，不等同于真实ePDMS完整公式；最终分数始终独立重算。实际轨迹路线需生成全部K+1条原轨迹，在线直接输出已生成的选中轨迹；不能按一次原动作头成本汇报，也不据此重开真实轨迹搜索。</p></section>'''
 if cost:
  c=cost['rows'][0]['summary'];selection+='<section id="cost"><h2>原生实际轨迹参照的原图成本</h2><p>同一128个代表场景，每场景5次计时；每次重新解码前视及评分所用四相机，33候选合批、联合评分，直接输出选中轨迹。没有加载辅助模型，也使用完整官方Nav2权重，不做适配。</p><div class="tablebox"><table><thead><tr><th>路线</th><th>P50 ms</th><th>P95 ms</th><th>峰值已分配 GiB</th><th>峰值保留 GiB</th></tr></thead><tbody><tr><td>原生实际33轨迹评分</td>'+''.join('<td>'+f'{v:.3f}'+'</td>' for v in [c['latency_ms']['P50'],c['latency_ms']['P95'],c['peak_allocated_GiB'],c['peak_reserved_GiB']])+'</tr></tbody></table></div><p>原图选择、五噪声轨迹和真实v2评分独立核对；内部日志分数容差与真正ePDMS容差分开。全部16个独立单卡副本保留，以预声明card0汇报；不同运行的主机负载可以不同，不宣称车端或极致最优时延。并行重叠按实际事件区间计算，不把分段P50直接相加。</p><details><summary>完整原图性能记录</summary><pre style="white-space:pre;overflow:auto;max-height:600px">'+h(json.dumps(cost,ensure_ascii=False,indent=2))+'</pre></details></section>'
 overview='<section id="summary"><h2>本批要回答什么</h2><p>核心证据围绕修复来源、子空间和专家结构；选择模块只保留直接读出与原生评分两个重要参照。每个候选库都必须经过自己的真实反馈和匹配端到端训练，不能只看Oracle或沿用旧选择器。</p>'+flow+table(models)+bars(models)+'<details><summary>各项结论的边界</summary><p>Oracle变化定位候选能力，普通分和选择损失定位兑现程度。单训练seed的差异仍包含优化波动；会话配对区间不替代训练重复。不同设计共享瓶颈时，持平不等于永久排除该路线；本批也不预设任何消融必然降低成绩。</p></details></section>'
 if cost and (R.parent/'1106-il_v2_k32_cross_benchmark_evaluation/deployment_final_v2/ACCEPTANCE.json').exists():
  measured=read(R.parent/'1106-il_v2_k32_cross_benchmark_evaluation/deployment_final_v2/ACCEPTANCE.json')['records'];lines=[]
  for q in measured+[cost['rows'][0]['summary']]:lines.append('<tr><td>'+h(q['name'])+'</td>'+''.join('<td>'+f'{v:.3f}'+'</td>'for v in [q['latency_ms']['P50'],q['latency_ms']['P95'],q['peak_allocated_GiB']])+'</tr>')
  selection+='<section id="sharedcost"><h2>同型号单卡的共同参考</h2><div class="tablebox"><table><thead><tr><th>路线</th><th>P50 ms</th><th>P95 ms</th><th>峰值已分配GiB</th></tr></thead><tbody>'+''.join(lines)+'</tbody></table></div><p>以实际合批和并行后的原图端到端结果为准，不按动作头调用数推测时延。这里严格使用官方Nav2检查点与v2排序系数，没有训练或适配；不以旧Nav1权重加v2系数的混合迁移结果代替正式对照。参考测量不宣称极致最优或车端实测。</p></section>'
 if base and len(models)==22 and (R/'figures_d4_v3/COMPLETE.json').exists():
  from report_evidence_sections_v4 import render
  sections=render(R,models,base);front=sections['frontend']+front;struct=sections['dimension']+struct+sections['curves'];overview=sections['summary']+overview;selection=sections['selection']+selection
 from raw_cost_sections_v2 import render as raw_cost_render
 amended_cost=raw_cost_render(R,strict);struct+=amended_cost;selection+=amended_cost;overview+=amended_cost
 legacy=R/'accepted/A7_NATIVE_REFERENCE.json'
 if legacy.exists():selection+='<details><summary>归档参考：旧Nav1＋v2系数＋未适配前视</summary><p>旧TEST 88.8688完整保留，只作为混合迁移诊断，不是正式官方DrivoR/v2对照；旧性能也不进入正式对照主表。</p><code>'+h(legacy)+'</code></details>'
 pages=[('frontend_ablations.html','前端配对与专家构建',front),('dimension_and_expert_count.html','子空间维度与专家数量',struct),('selection_ablations.html','行为摘要与选择参照',selection),('ablation_summary.html','第十六批综合结论',overview)]
 for filename,title,body in pages:
  toc={'frontend_ablations.html':[('A1_SHUFFLE','同场景配对'),('A3_RANDOM_GROUP','方向分组'),('A4_RANDOM384','方向来源')],'dimension_and_expert_count.html':[('dims','空间维度'),('K','专家数量')],'selection_ablations.html':[('A6','直接候选读出'),('A7','原生评分参照')],'ablation_summary.html':[('conclusion_findings','主要结论'),('summary','全部结果')]}[filename];links=''.join('<a href="#'+anchor+'">'+label+'</a>' for anchor,label in toc);state=('正式结果已独立验收' if strict else '进度稿：仅展示已验收结果，缺项不补数');header='<h1>'+title+'</h1><p class="muted">第十六批 · '+titlebase+' · '+state+'</p>'
  text='<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+STYLE+'</style><nav><b>IL/v2 K32 研究汇报</b>'+links+'<a href="#protocol">统一评价口径</a></nav><main>'+header+'<p class="note">独立K8路线和视觉头消融均已取消。所有比较直接对齐最终冻结的K32新主配置；旧E1、RL核心或K10均不代替基准。</p>'+body+'<section id="protocol"><h2>口径、来源与限制</h2>'+protocol+'<details><summary>复核入口</summary><p><code>'+h(str(R/'PLAN.md'))+'</code></p><p><code>'+h(str(freeze))+'</code></p><p><code>'+h(str(R/'resources/LIBRARY_TASK_GRAPH_EXTENDED_V2.json'))+'</code></p><p><code>'+h(str(R/'accepted'))+'</code></p><p>队列COMPLETE仅表示进程退出；本页普通数字均来自独立全数组重算接受记录。实际样本清单、真实候选反馈、Oracle和训练来源保存在本批目录，历史产出不覆盖。</p></details></section><footer>生成：'+datetime.datetime.now(datetime.timezone.utc).isoformat()+'；所有分数为ePDMS，HUGSIM另表不得混用。</footer></main></html>'
  if strict and (OUT/filename).exists():
   old=OUT/filename;backup=R/'provenance/reports_before_identity_conclusions_v6'/filename;backup.parent.mkdir(parents=True,exist_ok=True)
   if not backup.exists():backup.write_bytes(old.read_bytes())
  (OUT/filename).write_text(text)
 if strict:(R/'resources/REPORTS_COMPLETE_V6.json').write_text(json.dumps(dict(status='PASS_B16_REPORTS_BUILT',reports=[ref(OUT/p[0]) for p in pages],ordinary_models=len(models),baseline=ref(freeze),source_results=[m['receipt'] for m in models]),indent=2)+'\n')
 print('B16_REPORTS_WRITTEN',len(models),'strict',strict,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--strict',action='store_true');main(p.parse_args().strict)
