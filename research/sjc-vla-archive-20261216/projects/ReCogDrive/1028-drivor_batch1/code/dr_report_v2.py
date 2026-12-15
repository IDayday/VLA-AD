from dr_common import *
import html,base64
from html.parser import HTMLParser
H=lambda x:html.escape(str(x))
def table(headers,rows,left=(0,)):
 def row(vals,tag):return '<tr>'+''.join(f'<{tag}'+(' class="left"' if j in left else '')+'>'+str(v)+f'</{tag}>' for j,v in enumerate(vals))+'</tr>'
 return '<div class="scroll"><table><thead>'+row([H(x) for x in headers],'th')+'</thead><tbody>'+''.join(row(r,'td') for r in rows)+'</tbody></table></div>'
def fold(title,body):return '<details><summary>'+H(title)+'</summary>'+body+'</details>'
def bars(a,b):
 maximum=max(a['frequencies']+b['frequencies'])*100;out=['<svg viewBox="0 0 1080 390" role="img" aria-label="64候选实际与并列均分Oracle选择频率">'];out+=['<text x="60" y="20" font-size="15" fill="#177b78">绿色：实际选择</text><text x="300" y="20" font-size="15" fill="#d18a28">橙色：并列均分Oracle</text>']
 for k in range(64):
  x=60+k*15
  for j,(v,color) in enumerate([(a['frequencies'][k]*100,'#177b78'),(b['frequencies'][k]*100,'#d18a28')]):
   height=v/max(maximum,1e-9)*280;out.append(f'<rect x="{x+j*6}" y="{325-height:.2f}" width="6" height="{height:.2f}" fill="{color}"><title>ID{k}: {v:.3f}%</title></rect>')
  if k%4==0:out.append(f'<text x="{x}" y="348" font-size="11">{k}</text>')
 out.append(f'<text x="5" y="48" font-size="12">{maximum:.1f}%</text><text x="5" y="325" font-size="12">0%</text><text x="390" y="380" font-size="14">官方查询槽ID（0–63）</text></svg>');return ''.join(out)
def embed('TEST_selection_matrix.png'):
 import numpy as np
 x=matrix/max(1,matrix.sum());v=np.log1p(x*10000);maximum=float(v.max());out=['<svg viewBox="0 0 700 720" role="img" aria-label="实际选择与并列均分Oracle矩阵">']
 for i in range(64):
  for j in range(64):
   opacity=float(v[i,j]/maximum) if maximum else 0;out.append(f'<rect x="{45+j*10}" y="{25+i*10}" width="10" height="10" fill="#1b7777" opacity="{opacity:.4f}"><title>实选{i} → Oracle{j}: {matrix[i,j]:.3f}场景权重</title></rect>')
 out+=['<text x="240" y="695" font-size="16">横轴：Oracle ID；纵轴：实际选择ID</text><text x="140" y="717" font-size="13">颜色按log(1＋全量占比×10000)缩放，便于查看稀少单元</text></svg>'];return ''.join(out)
class Check(HTMLParser):
 def __init__(self):super().__init__();self.ids=[];self.links=[];self.tables=0;self.details=0;self.external=[];self.download=[];self.align_bad=0;self.rows=[];self.row=[]
 def handle_starttag(self,t,attrs):
  a=dict(attrs)
  if 'id'in a:self.ids.append(a['id'])
  if 'href'in a:self.links.append(a['href'])
  if 'download'in a:self.download.append(a)
  if t in ['script','img','link'] and ('src'in a or 'href'in a) and not a.get('src','').startswith('data:'):self.external.append(a)
  if t=='table':self.tables+=1;self.rows=[]
  if t=='details':self.details+=1
  if t=='tr':self.row=[]
  if t in ['th','td']:self.row.append('left'in a.get('class','').split())
 def handle_endtag(self,t):
  if t=='tr':self.rows.append(self.row)
  if t=='table' and self.rows:self.align_bad+=sum(r!=self.rows[0] for r in self.rows[1:])
def embed(name):
 return '<img style="width:100%;max-width:1100px" alt="'+H(name)+'" src="data:image/png;base64,'+base64.b64encode((ROOT/'analysis/figures'/name).read_bytes()).decode()+'">'
def main():
 setup('report',1);import numpy as np
 a=read(ROOT/'analysis/COMPLETE.json');acc=read(ROOT/'analysis/ACCEPTANCE.json');assert acc['status']=='PASS_DR1_INDEPENDENT_ACCEPTANCE';pops=a['populations'];test=pops['TEST'];sections=[]
 def section(k,t,b):sections.append((k,t,b))
 lead=f'<p class="lead">官方64查询模型完整TEST {test["scenes"]:,}例：实际选择 <strong>{test["actual_PDMS"]:.4f}</strong>，Oracle <strong>{test["oracle_PDMS"]:.4f}</strong>。实际使用 <strong>{test["actual"]["used"]}/64</strong>个ID，并列均分Oracle涉及 <strong>{test["oracle_fractional"]["used"]}/64</strong>个ID。</p>'
 lead+=f'<div class="note">实际最常用8个ID覆盖{test["actual"]["top_coverage"]["8"]*100:.2f}%；并列均分Oracle最常用8个ID覆盖{test["oracle_fractional"]["top_coverage"]["8"]*100:.2f}%。{test["multiple_best_fraction"]*100:.2f}%场景有多个并列最高分，不能把默认argmax频率直接理解成专家能力分布。</div>'
 lead+=f'<p>另有{sum(test["unique_best"]["counts"]):,.0f}个唯一最佳场景；其中{test["unique_best"]["used"]}个ID成为过唯一最佳，前8个占{test["unique_best"]["top_coverage"]["8"]*100:.2f}%。这部分赢家比包含大量平局的总体分布更集中。</p>'
 lead+='<p>这些是同一个模型的64个可学习查询槽，不是64套独立参数专家。频率广泛只证明多个槽参与选择；是否形成不同风格，还须结合同导航条件的行为差异与跨场景稳定性判断。</p>'+embed('TEST_candidate_frequency.png')
 section('results','主要结论与64候选分布',lead)
 section('reproduce','官方复现与完整数据范围',table(['数据','场景','实际PDMS','Oracle','遗憾','均匀候选PDMS','最佳固定ID／均分'],[[pop,f'{v["scenes"]:,}',f'{v["actual_PDMS"]:.4f}',f'{v["oracle_PDMS"]:.4f}',f'{v["regret"]:.4f}',f'{v["uniform_candidate_PDMS"]:.4f}',f'{v["best_fixed_candidate_id"]}／{v["best_fixed_candidate_PDMS"]:.4f}'] for pop,v in pops.items()])+'<p>FULL_TRAIN=103,288例训练侧；TEST=12,146例。固定官方25epoch权重、原64候选顺序、原生评分组合，FP32输出；模型eval，不是扩散采样，不重复制造S0–S4。真实PDMS只用于事后评价／Oracle。</p>')
 body='<p>Top-k为按当前分布频率排序后，最常用k个ID的累计比例，是分布描述，不是用这些ID重新运行模型的成绩。有效数量是熵指数：64个均匀使用时为64，完全集中一个时为1。</p>'
 for pop in ['FULL_TRAIN','TEST']:
  body+=table(['数据／分布','使用ID','Top1','Top4','Top8','Top16','Top32','有效数量'],[[pop+'／'+label,v['used']]+[f'{v["top_coverage"][str(k)]*100:.2f}%' for k in [1,4,8,16,32]]+[f'{v["effective_entropy"]:.2f}'] for label,v in [('实际',pops[pop]['actual']),('Oracle默认首个',pops[pop]['oracle_first']),('Oracle并列均分',pops[pop]['oracle_fractional']),('唯一最佳场景',pops[pop]['unique_best'])]])
 body+=embed('TEST_cumulative_selection.png')
 body+=fold('Oracle平局和近优定义',table(['数据','多个最佳比例','最佳数量均值','最佳数量中位数','距离最佳≤0.1分的数量均值'],[[pop,f'{v["multiple_best_fraction"]*100:.2f}%',f'{v["tie_count_mean"]:.2f}',v['tie_count_median'],f'{v["near_best_count_mean"]:.2f}'] for pop,v in pops.items()])+'<p>主并列容差为1e−6 PDMS（0–1评分的1e−8）。每个场景的Oracle总权重为1，在全部并列最佳ID之间均分；另保留每ID是否参与并列最佳的场景数。近优容差0.1PDMS，作为敏感性描述，不改变实际选择。唯一最佳仅统计主容差下只有一个最佳的场景。</p>')
 section('concentration','是否集中在少数候选',body)
 body=''
 for pop in ['TEST','FULL_TRAIN']:
  v=pops[pop];rows=[]
  for c in v['candidates']:rows.append([c['id'],c['selected_count'],f'{c["selected_count"]/v["scenes"]*100:.2f}%',c['oracle_first_count'],f'{c["oracle_fractional_count"]/v["scenes"]*100:.2f}%',f'{c["oracle_participation"]/v["scenes"]*100:.2f}%',c['unique_best_count'],f'{c["PDMS"]:.4f}',f'{c["exclusive_oracle_contribution"]:.6f}'])
  body+=fold(pop+'：全部64个ID的频率、质量与独占贡献',table(['ID','实选次数','实选占比','默认Oracle次数','均分Oracle占比','参与Oracle场景比例','唯一最佳次数','固定使用均分','移除该ID的Oracle损失'],rows))
 body+='<p>“移除该ID的Oracle损失”按各场景最高分与删除后最高分的差求全量均值；重复最佳不产生独占贡献。不能因为某ID很少唯一获胜，就认为它在实际选择或容错中没有价值。</p>'
 section('allids','64个查询槽逐项账本',body)
 body='<p>按导航指令编码分层比较，避免把大量直行与少量转弯的场景比例误当成候选风格。路径长度、末端横向位移和末端航向是行为摘要，不为查询槽强加语义名称。</p>'
 for pop in ['TEST','FULL_TRAIN']:
  for nav,v in pops[pop]['navigation'].items():
   rows=[[k,f'{v["actual"]["frequencies"][k]*100:.2f}%',f'{v["oracle_fractional"]["frequencies"][k]*100:.2f}%',f'{v["trajectory_mean_by_id"]["path_m"][k]:.2f}',f'{v["trajectory_mean_by_id"]["end_lateral_m"][k]:.2f}',f'{v["trajectory_mean_by_id"]["end_heading_rad"][k]:.3f}'] for k in range(64)]
   body+=fold(f'{pop}／导航编码{nav}／{v["scenes"]:,}场景',table(['ID','实选比例','均分Oracle比例','平均路径长度m','末端横向m','末端航向rad'],rows))
 section('styles','是否形成64种不同风格',body)
 with np.load(test['matrix']['path']) as z:matrix=z['actual_to_fractional_oracle']
 section('matrix','实际选择与Oracle之间的对应',f'<p>TEST中实际选到并列最佳的比例为{test["selected_is_best"]*100:.2f}%，平均遗憾{test["regret"]:.4f}PDMS。矩阵行是实际选择、列是Oracle；Oracle并列时均分，每个场景合计权重1。</p>'+embed('TEST_selection_matrix.png'))
 copy=read(ROOT/'manifests/OFFICIAL_COPY.json');body=table(['事项','记录'],[['官方源码',copy['official_commit']],['复制范围',f'{len(copy["files"])}个官方树／官方资产文件，{copy["bytes"]:,}字节；没有复制师兄私人后续提交、exp或自编脚本。'],['官方权重',str(OFFICIAL)],['场景编码复用','复用上批无损四相机编码；当前镜像新鲜完整官方前向与复用路径逐位一致，单卡64条真实评分逐条核验通过。'],['并行','四授权研究DLC共享队列，逐场景官方生成；64候选真实评分并行CPU池，不把64条一起归一化进度。'],['原生评分','批量滚动后每条候选单独对PDM参考归一化；与逐条官方pdm_score比对。'],['环境','用户提供镜像；未安装或更改公共依赖。旧NumPy2缓存使用任务私有Unpickler映射到当前NumPy命名空间。']],(0,1))
 body+=fold('全部工程验收', '<pre>'+H(json.dumps(acc,ensure_ascii=False,indent=2))+'</pre>')
 body+=fold('工程失败与版本记录','<p>第一次官方树导出遇到nuPlan内的相对符号链接，改为核查链接仍位于官方树内后保留；未引用外部私人源码。首次DSW评分遇到旧缓存NumPy命名空间差异，用私有读取适配解决。首16卡批量生成未满足串行一致性阈值，保留失败输出，改为逐场景执行官方路径；旧待领取任务归档，新v2全量独立运行。未将工程失败计科学负结果。</p>')
 body+=fold('复核入口','<pre>'+H(json.dumps(dict(root=str(ROOT),plan=str(ROOT/'PLAN.md'),analysis=str(ROOT/'analysis/COMPLETE.json'),all_candidates=str(ROOT/'runs/FORMAL/PLANS.npy'),all_true_components=str(ROOT/'analysis/COMPONENTS.npy'),selected=str(ROOT/'runs/FORMAL/SELECTED.npy'),official_copy=str(ROOT/'manifests/OFFICIAL_COPY.json')),ensure_ascii=False,indent=2))+'</pre>')
 section('appendix','方法、来源与验收',body)
 css='*{box-sizing:border-box}body{margin:0;background:#f1f5f8;color:#24374a;font:15px/1.8 -apple-system,BlinkMacSystemFont,"Microsoft YaHei",sans-serif}aside{position:fixed;top:0;bottom:0;width:235px;background:#163b4d;color:white;padding:30px 22px;overflow:auto}aside a{display:block;color:#dcebf1;padding:9px 0;text-decoration:none;font-size:13px}main{margin-left:235px;padding:35px 40px 80px;max-width:1500px}header{background:linear-gradient(115deg,#163c50,#23736e);color:white;padding:30px;border-radius:14px}h1{font-size:28px;margin:0}section{background:white;margin:22px 0;padding:28px;border:1px solid #dce6ed;border-radius:12px;scroll-margin-top:16px}h2{font-size:22px;color:#17475b;margin-top:0}.lead{font-size:18px}.note{background:#ecf6f4;border-left:4px solid #27827b;padding:15px}.scroll{overflow-x:auto;margin:16px 0}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:center;padding:9px 11px;border-bottom:1px solid #e3e9ee}th{background:#edf3f6;white-space:nowrap}th.left,td.left{text-align:left}details{border:1px solid #dce6ed;border-radius:8px;padding:10px 14px;margin:14px 0}summary{cursor:pointer;font-weight:600;color:#24596d}svg{max-width:1100px;width:100%}pre{background:#f3f6f8;padding:14px;white-space:pre-wrap;word-break:break-all;max-height:600px;overflow:auto;font-size:12px}@media(max-width:900px){aside{position:relative;width:auto}main{margin:0;padding:15px}section{padding:18px}}'
 nav=''.join(f'<a href="#{k}">{i+1}. {H(t)}</a>' for i,(k,t,_) in enumerate(sections));content=''.join(f'<section id="{k}"><h2>{H(t)}</h2>{b}</section>' for k,t,b in sections);s='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DrivoR第一批｜64候选选择分布</title><style>'+css+'</style></head><body><aside><strong>DrivoR · 第一批</strong><p>官方复现与候选分工</p>'+nav+'</aside><main><header><h1>64条候选，究竟用了多少？</h1><p>实际选择 × Oracle并列校正 × 完整训练／测试</p></header>'+content+'</main></body></html>'
 ck=Check();ck.feed(s);assert len(ck.ids)==len(set(ck.ids)) and all(x[1:] in ck.ids for x in ck.links if x.startswith('#')) and not ck.external and not ck.download and ck.align_bad==0
 out=WORK/'doc/work-output/1028-drivor_batch1/drivor_candidate_distribution.html';out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists();out.write_text(s)
 atomic(ROOT/'analysis/REPORT_VALIDATION.json',dict(status='PASS_DR1_HTML',time=stamp(),report=ref(out),tables=ck.tables,folds=ck.details,anchors=len(ck.ids),no_external_assets=True,columns_aligned=True,browser_visual_check=False,source=ref(__file__)),True);print('REPORT_PASS',out,flush=True)
if __name__=='__main__':main()
