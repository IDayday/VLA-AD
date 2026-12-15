"""Data-driven report conclusions and standalone plot embedding."""
import json,base64,html
from pathlib import Path
def render(R,models,base):
 def read(p):return json.loads(Path(p).read_text())
 def pic(name,caption):
  p=R/'figures_clear_v4'/(name+'.png')
  if not p.exists():return ''
  return '<figure><img loading="lazy" style="max-width:100%;height:auto" alt="'+html.escape(caption)+'" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"><figcaption>'+html.escape(caption)+'</figcaption></figure>'
 def table(headers,rows):return '<div class="tablebox"><table><thead><tr>'+''.join('<th>'+h+'</th>'for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>'for x in row)+'</tr>'for row in rows)+'</tbody></table></div>'
 result={};front=[]
 for kind,name in [('A1_SHUFFLE','打乱同场景配对'),('A3_RANDOM_GROUP','大小匹配随机分组'),('A4_RANDOM384','独立随机384维偏置')]:
  a=[m for m in models if m['kind']==kind]
  if len(a)!=3:continue
  ordinary=[m['result']['population_metrics']['TEST']['ePDMS']for m in a];oracle=[next(x['Oracle_ePDMS']for x in m['result']['Oracle']if x['population']=='TEST')for m in a];front.append([name,f'{min(ordinary):.4f}—{max(ordinary):.4f}',f'{sum(ordinary)/3:.4f}',f'{min(ordinary)-base["TEST"]:+.4f}—{max(ordinary)-base["TEST"]:+.4f}',f'{min(oracle):.4f}—{max(oracle):.4f}'])
 result['frontend']='<section><h2>候选能力与实际兑现分开看</h2>'+table(['构造对照','三构库普通TEST范围','三构库均值','对冻结主方法差值范围','联合Oracle范围'],front)+'<p>三构库seed展示方向随机性，不等于三个训练seed。先看Oracle是否失去有效候选，再看普通选择还能兑现多少；不能把相对主方法的全部差值单独归因于一个网络或一个子空间。</p>'+pic('frontend_all_banks_v1','三项对照共用纵轴；展示全部三构库seed、绝对TEST标注与会话配对95%区间。')+'</section>'
 rows=[]
 for m in sorted([m for m in models if m['kind']=='A2_DIMENSION'],key=lambda m:m['dimension']):
  z=m['result'];rows.append(['D'+str(m['dimension'])]+[f'{next(x["Oracle_ePDMS"]for x in z["Oracle"]if x["population"]==p):.4f}'for p in ['TRAIN','TUNE','TEST']]+[f'{z["population_metrics"][p]["ePDMS"]:.4f}'for p in ['TRAIN','TUNE','TEST']])
 fb=read(base['feedback']['path']);mainrows=[]
 for p in ['TRAIN','TUNE','TEST']:mainrows.append(read(Path(base['scorer']['path']).parent/f'evaluation/{p}/COMPLETE.json')['ePDMS'])
 rows.append(['D48新主配置']+[f'{next(x["Oracle_ePDMS"]for x in fb["rows"]if x["population"]==p):.4f}'for p in ['TRAIN','TUNE','TEST']]+[f'{x:.4f}'for x in mainrows]);rows.sort(key=lambda row:int(''.join(c for c in row[0] if c.isdigit())))
 result['dimension']='<section><h2>训练和留出：上限与普通模型同时报告</h2>'+table(['空间','TRAIN Oracle','TUNE Oracle','TEST Oracle','TRAIN普通','TUNE普通','TEST普通'],rows)+pic('dimension_TRAIN_TEST_joint_Oracle_and_ordinary_v1','保持同一K32分组与固定算子族：TRAIN和TEST都展示联合上限及普通选择。')+'<p>这一维度对照使用固定中心偏置，没有对高维条件MLP进行无限扩宽或另选训练菜单。因此它检验当前正式配方的空间与方向保留，不足以单独评价所有全维条件算子的过拟合问题。</p></section>'
 result['curves']='<section><h2>参数曲线与真正选择成绩</h2>'+pic('dimension_and_K_coverage_vs_selection_v1','完整K和空间参数点；Oracle与普通成绩分开，候选数变化也会改变计算。')+'</section>'
 result['summary']='<section><h2>候选库覆盖与普通选择的关系</h2>'+pic('candidate_coverage_and_realized_quality_v1','每个点是已独立验收的一整套工作流；高Oracle不保证高普通选择。')+'<p>散点只描述关联。多个设计共享选择瓶颈、初始化与有限数据，持平不代表某一路线永远无效；反过来，单次变好也不能代替训练重复。正式新主配置的完整输入、拟合、训练、评价与部署操作规程另有详细报告。</p></section>'
 return result
