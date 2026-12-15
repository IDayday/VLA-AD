from nv2_common import *
import html
def table(headers,rows,left=()):
 return '<table><thead><tr>'+''.join(('<th style="text-align:'+('left' if i in left else 'center')+'">')+html.escape(str(h))+'</th>' for i,h in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<td style="text-align:'+('left' if i in left else 'center')+'">')+html.escape(str(v))+'</td>' for i,v in enumerate(row))+'</tr>' for row in rows)+'</tbody></table>'
def main():
 source=read(ROOT/'resources/SOURCE.json');model=read(ROOT/'resources/MODEL.json');accepted=read(ROOT/'ACCEPTANCE.json') if (ROOT/'ACCEPTANCE.json').exists() else None;single=[]
 for pop,label in [('TEST','测试集 navtest'),('TRAIN','后训练训练子集'),('TUNE','后训练验证集')]:
  p=ROOT/f'summary/{pop}/COMPLETE.json'
  if p.exists():
   d=read(p);m=d['mean5'];single.append([label,f'{d["scenes"]:,}',f'{m["BASE"]:.4f}',f'{m["BEST_FRONT"]:.4f}',f'{m["delta"]:+.4f}'])
  else:single.append([label,{'TEST':'12,146','TRAIN':'85,813','TUNE':'17,475'}[pop],'计算中','计算中','—'])
 if all((ROOT/f'summary/{p}/COMPLETE.json').exists() for p in ['TRAIN','TUNE']):
  ds=[read(ROOT/f'summary/{p}/COMPLETE.json') for p in ['TRAIN','TUNE']];n=sum(d['scenes'] for d in ds);vals={k:sum(d['scenes']*d['mean5'][k] for d in ds)/n for k in ['BASE','BEST_FRONT','delta']};single.append(['二者合并（非独立测试）',f'{n:,}',f'{vals["BASE"]:.4f}',f'{vals["BEST_FRONT"]:.4f}',f'{vals["delta"]:+.4f}'])
 two=read(ROOT/'summary/NAVHARD_TWO_STAGE/COMPLETE.json') if (ROOT/'summary/NAVHARD_TWO_STAGE/COMPLETE.json').exists() else None
 trows=[]
 for mode,label in [('BASE','原始 Base'),('BEST_FRONT','CEM单前视修复模型（补充）')]:
  rr=[r for r in two['rows'] if r['mode']==mode] if two else []
  trows.append([label,'225组／450原始帧＋5,462补充帧',f'{sum(r["stage_one"] for r in rr)/5:.4f}' if rr else '计算中',f'{sum(r["stage_two"] for r in rr)/5:.4f}' if rr else '计算中',f'{sum(r["ePDMS"] for r in rr)/5:.4f}' if rr else '计算中'])
 status='固定模型评价及独立验收通过；旧两库Oracle另列' if accepted else '设施已准备，完整评价进行中'
 conclusion='冻结当前单前视最佳模型，检验旧指标上的改进在新评价下是否仍然成立。此处不做训练，也不按 ePDMS 重新挑选专家或权重。'
 if accepted:
  test=next(r for r in accepted['single_stage'] if r['population']=='TEST');conclusion=f'单阶段测试 ePDMS：Base {test["Base"]:.4f} → 修复模型 {test["Best_front"]:.4f}（{test["delta"]:+.4f}）。两阶段 navhard：Base {two["mean5"]["BASE"]:.4f} → 修复模型 {two["mean5"]["BEST_FRONT"]:.4f}（{two["mean5"]["delta"]:+.4f}）。两种分数来自不同场景和聚合方式。'
 components=table(['评价变化','直观含义'],[['DDC／TLC','把逆向行驶、红灯违规加入乘法惩罚。'],['LK','检查是否长时间偏离车道中心；路口按官方规则处理。'],['HC','舒适度考虑当前计划与已有运动历史是否一致。'],['EC','对比真实相邻帧分别给出的计划是否相互一致；在整个人口收齐后计算。'],['人类违规过滤','按官方规则，对人类参考轨迹也违反的指标免除对应惩罚。']],left=(1,))
 details=''
 if accepted:
  fields=[('no_at_fault_collisions','NC'),('drivable_area_compliance','DAC'),('driving_direction_compliance','DDC'),('traffic_light_compliance','TLC'),('time_to_collision_within_bound','TTC'),('ego_progress','EP'),('lane_keeping','LK'),('history_comfort','HC'),('two_frame_extended_comfort','EC')]
  rows=[]
  for pop in accepted['single_stage']:
   for key,label in fields:
    b=pop['metrics']['BASE'][key];m=pop['metrics']['BEST_FRONT'][key];rows.append([pop['population'],label,f'{100*b:.3f}',f'{100*m:.3f}',f'{100*(m-b):+.3f}'])
  details='<details><summary>展开CEM附加模型的单阶段分项均值（百分制；不等于对总分的可加贡献）</summary>'+table(['数据','分项','Base','修复模型','差值'],rows)+'</details>'
 oracle_rows=[]
 for population,label in [('TEST','单阶段TEST'),('TRAIN','单阶段TRAIN'),('TUNE','单阶段TUNE'),('NAVHARD','两阶段navhard')]:
  op=ROOT/f'oracle_two/summary/{population}/COMPLETE.json'
  if population=='NAVHARD' and (ROOT/'oracle_two/resources/PCL_ACTIVE_VERSION.json').exists():op=Path(read(ROOT/'oracle_two/resources/PCL_ACTIVE_VERSION.json')['summary']['path'])
  if op.exists() and (ROOT/f'oracle_two/audit/{population}/COMPLETE.json').exists():
   for r in read(op)['rows']:oracle_rows.append([label,r['library'],f"{r['Base']:.4f}",f"{r['Oracle']:.4f}",f"{r['delta_Base']:+.4f}"])
  else:
   for lib in ['D_C8_original','D_C8_double']:oracle_rows.append([label,lib,'—','计算中','—'])
 oracle_table=table(['数据','专家库','Base','事后上限','相对Base'],oracle_rows)
 primary_root=ROOT/'main_no_cem';primary_model=read(primary_root/'resources/MODEL.json') if (primary_root/'resources/MODEL.json').exists() else None;primary_accepted=read(primary_root/'ACCEPTANCE.json') if (primary_root/'ACCEPTANCE.json').exists() else None;primary_single=[];primary_two=[]
 for pop,label in [('TEST','测试集 navtest'),('TRAIN','后训练训练子集'),('TUNE','后训练验证集')]:
  pp=primary_root/f'summary/{pop}/COMPLETE.json'
  if pp.exists():
   dd=read(pp);mm=dd['mean5'];primary_single.append([label,f'{dd["scenes"]:,}',f'{mm["BASE"]:.4f}',f'{mm["MAIN_FRONT"]:.4f}',f'{mm["delta"]:+.4f}'])
  else:primary_single.append([label,{'TEST':'12,146','TRAIN':'85,813','TUNE':'17,475'}[pop],'沿用Base','计算中','—'])
 pp=primary_root/'summary/NAVHARD/COMPLETE.json'
 if pp.exists():
  dd=read(pp);primary_two.append(['非CEM增强库单前视','225组／5912帧',f'{sum(r["stage_one"] for r in dd["rows"])/5:.4f}',f'{sum(r["stage_two"] for r in dd["rows"])/5:.4f}',f'{dd["mean5"]["MAIN_FRONT"]:.4f}'])
 else:primary_two.append(['非CEM增强库单前视','225组／5912帧','计算中','计算中','计算中'])
 primary_two.insert(0,trows[0]);primary_conclusion='优先补齐非CEM最强单前视模型的单阶段与两阶段v2评价。此前CEM模型仅作附加，原力度／增强力度Oracle另列。'
 pp=primary_root/'summary/TEST/COMPLETE.json'
 if pp.exists():
  dd=read(pp)['mean5'];primary_conclusion=f'非CEM单前视测试 ePDMS：Base {dd["BASE"]:.4f} → {dd["MAIN_FRONT"]:.4f}（{dd["delta"]:+.4f}）。'
  if (primary_root/'summary/NAVHARD/COMPLETE.json').exists():
   tt=read(primary_root/'summary/NAVHARD/COMPLETE.json')['mean5'];primary_conclusion+=f' 两阶段navhard：Base {tt["BASE"]:.4f} → {tt["MAIN_FRONT"]:.4f}（{tt["delta"]:+.4f}）。'
 status='非CEM主评价独立验收通过；Oracle另列' if primary_accepted else '非CEM主评价进行中；CEM仅附加'
 statistics=read(ROOT/'resources/FINAL_STATISTICS.json') if (ROOT/'resources/FINAL_STATISTICS.json').exists() else None
 intervals=''
 if statistics:
  rr=[r for r in statistics['rows'] if r['model']=='NON_CEM_PRIMARY']
  intervals='<details><summary>主模型增益的会话重采样区间</summary>'+table(['评价范围','采集会话数','增益','会话95%区间'],[[r['population'],r['collection_sessions'],f'{r["delta"]:+.4f}','['+', '.join(f'{v:+.4f}' for v in r['session_bootstrap_95CI'])+']'] for r in rr])+'<p>以采集会话为整体重采样4,000次，保留相邻帧和两阶段组内关联。区间固定当前权重与S0—S4，不包含训练种子不确定性；历史TEST已用于研究比较，不能据此称为全新独立确认。</p></details>'
  component_rows=[]
  for r in rr:
   for key,label in fields:
    b=r['metrics']['BASE'][key];m=r['metrics']['MODEL'][key];component_rows.append([r['population'],label,f'{100*b:.3f}',f'{100*m:.3f}',f'{100*(m-b):+.3f}'])
  details='<details><summary>非CEM主模型的分项均值（百分制，不是对总分的可加贡献）</summary>'+table(['数据','分项','Base','非CEM主模型','差值'],component_rows)+'</details>'+details
 noise=[]
 for pop in ['TEST','TRAIN','TUNE']:
  p=ROOT/f'summary/{pop}/COMPLETE.json'
  if p.exists():
   d=read(p)
   for r in d['rows']:noise.append([pop,'Base' if r['mode']=='BASE' else 'CEM补充',r['noise'],f'{r["ePDMS"]:.4f}',r['EC_available']])
  pp=primary_root/f'summary/{pop}/COMPLETE.json'
  if pp.exists():
   for r in read(pp)['rows']:noise.append([pop,'非CEM主模型',r['noise'],f'{r["ePDMS"]:.4f}',r['EC_available']])
 body=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NAVSIM v2 ePDMS 独立复评</title><style>
 :root{{--ink:#172b41;--muted:#607187;--line:#dbe4ed;--accent:#176c7e}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fa;color:var(--ink);font:16px/1.75 system-ui,sans-serif}}nav{{position:fixed;left:0;top:0;width:225px;height:100vh;padding:30px 20px;background:#142e45;color:white}}nav a{{display:block;color:#d3e5f0;text-decoration:none;padding:9px 0}}main{{max-width:1200px;margin:0 auto 0 250px;padding:35px 30px 80px}}header,section{{background:white;border:1px solid var(--line);border-radius:12px;padding:27px;margin-bottom:23px}}h1{{font-size:29px;line-height:1.45;margin:8px 0 15px}}h2{{font-size:22px}}.tag{{color:var(--accent);font-weight:700}}.lead{{font-size:18px}}.sub{{color:var(--muted);font-size:14px}}table{{border-collapse:collapse;width:100%;margin:20px 0;font-size:14px}}th,td{{padding:12px 10px;border-bottom:1px solid var(--line);text-align:center;vertical-align:top}}th{{background:#edf4f7}}details{{border:1px solid var(--line);padding:16px;margin-top:20px;border-radius:8px}}summary{{cursor:pointer;color:var(--accent);font-weight:600}}code{{font-size:13px;overflow-wrap:anywhere}}a{{color:var(--accent)}}@media(max-width:900px){{nav{{position:static;width:auto;height:auto}}nav a{{display:inline-block;margin-right:16px}}main{{margin:0;padding:18px}}}} </style>
 <nav><b>NAVSIM v2 独立评价</b><a href="#summary">核心结果</a><a href="#one">单阶段</a><a href="#two">两阶段</a><a href="#oracle">两套旧库的事后上限</a><a href="#metric">评价方式</a><a href="#protocol">固定模型与协议</a><a href="#audit">证据与复核</a></nav><main>
 <header id="summary"><div class="tag">{status} · 独立任务，不计入第12／13批</div><h1>冻结单前视模型与旧专家库的 NAVSIM v2 复评</h1><p class="lead">{primary_conclusion}</p><p><b>汇报定位：</b>主表固定非CEM增强库的最强单前视模型；此前CEM替换库仅在附加表中报告。Oracle仅保留原力度与增强力度旧两库，CEM Oracle已取消。</p><p class="sub">更新时间：{stamp()} UTC。统一报告 S0—S4 平均、百分制；Base 与修复模型逐场景、同噪声配对。</p></header>
 <section id="one"><h2>相同真实场景上的单阶段 ePDMS</h2>{table(['数据范围','场景数','Base','非CEM单前视主模型','增益'],primary_single)}{intervals}<details><summary>附加：此前CEM单前视模型</summary>{table(['数据范围','场景数','Base','CEM单前视（补充）','增益'],single)}</details><p>TRAIN／TUNE 是当前后训练中的训练子集与验证集，合并构成原103,288例训练侧人口。训练侧是回测，验证集参与过历史选模；均与独立 navtest 分开。模型在本次新指标评价前已固定。</p></section>
 <section id="two"><h2>navhard 两阶段伪闭环 ePDMS</h2>{table(['模型','覆盖范围','第一阶段','第二阶段','两阶段 ePDMS'],primary_two)}<details><summary>附加：CEM模型的两阶段结果</summary>{table(['模型','覆盖范围','第一阶段','第二阶段','两阶段 ePDMS'],trows)}</details><p>每一组先评价原始观测，再评价多个偏移观测。根据第一阶段计划终点与第二阶段起点的距离加权，分别形成两帧对应的两阶段乘积，最后按官方225组平均。因此，总分不是表内两个阶段均值简单相乘。</p><p>此处使用官方反应式 IDM 交通；单阶段此次使用官方非反应式日志回放。两阶段补充观测均重新执行冻结的原图模型推理，单阶段复用经独立复现核对的实际输出轨迹。</p></section>
 <section id="oracle"><h2>原力度与增强力度专家库：离线事后上限</h2>{oracle_table}<p>各库均为Base＋八专家，分别评价，不跨库择优。每场景固定一位专家，五噪声共用；先平均噪声收益再优化。它们不属于可部署选择器成绩。</p><details><summary>为什么v2不能逐场景独立取最高分</summary><p>EC同时依赖相邻帧选中的两条计划。单阶段按相邻帧链做动态规划；两阶段还需计入第一阶段计划终点决定的第二阶段权重，并按官方组内乘积聚合。优化后用所选计划重新核对官方聚合。旧v1上限不直接沿用。</p></details></section>
 <section id="metric"><h2>新评价多检查了什么</h2>{components}<p>新指标不是旧 PDMS 换一个名字。必须使用 v2 的地图、历史与交通评价缓存重新仿真，并在所有计算分片收齐后补上跨帧舒适性和两阶段聚合。</p>{details}</section>
 <section id="protocol"><h2>保持模型与选择规则固定</h2><p>主评价固定 <code>SCAFFOLD_FAST_NATIVE_SYN_RANDOM_P20261027_R20261103</code>、自然TUNE主权重E2，旧PDMS测试92.4967。使用原增强八专家＋Base，不使用CEM；合成辅助分支只在训练存在，所有本次评价和部署均移除。原驾驶模型、三步辅助、前视视觉和评分参数全部冻结。</p><details><summary>CEM附加模型身份</summary><p>此前冻结的CEM补充模型是 <code>{model['name']}</code>，训练种子20261027、E4，旧指标测试 PDMS 为92.5154。它是历史预定末轮中的最高已验收观察；自然验证主权重为E3、92.4954。本次按用户“当前最佳成绩”固定E4，没有根据 ePDMS 重选。</p></details><p>两模型均只读取当前前视。原驾驶模型、三步辅助映射、评分模块、八专家＋Base 的候选库与力度均冻结；每场景固定一次选择，再在五组噪声下执行。Base 保持零干预。已有真实轨迹只是本次评价的输出复用，不作为模型选择专家的输入。</p><details><summary>源码、输入及复现边界</summary><p>官方 NAVSIM v2.2，commit <code>{source['git_commit']}</code>。使用任务私有源码与进程，与旧navsim命名空间隔离；没有覆盖公共依赖。v2缓存独立生成，旧v1评分缓存没有混用。原始日志、地图和图像只读。</p><p>这是一套历史开发模型的冻结复评；navtest曾参与此前研究结果比较，不称作全新的未见确认集。本任务不新增模型训练，也不研究在线九轨迹打分。</p></details></section>
 <section id="audit"><h2>证据与复核</h2><p>非CEM主模型的完整输出和验收位于 <code>main_no_cem/summary/</code>、<code>main_no_cem/ACCEPTANCE.json</code>；此前CEM补充模型位于根目录 <code>summary/</code>、<code>ACCEPTANCE.json</code>。旧两库Oracle统一见 <code>oracle_two/ACCEPTANCE.json</code>，两阶段摘要以 <code>oracle_two/resources/PCL_ACTIVE_VERSION.json</code> 指向的已验收版本为准。配对区间及分项统计见 <code>resources/FINAL_STATISTICS.json</code>。模型、数据、源码清单及阶段检查均保留。</p><p><a href="https://github.com/autonomousvision/navsim/blob/v2.2/docs/metrics.md">官方指标说明</a> · <a href="https://github.com/autonomousvision/navsim/blob/v2.2/navsim/planning/script/run_pdm_score_one_stage.py">单阶段参考实现</a> · <a href="https://github.com/autonomousvision/navsim/blob/v2.2/navsim/planning/script/run_pdm_score.py">两阶段参考实现</a></p><details><summary>展开五噪声明细与EC覆盖</summary>{table(['数据','模型','噪声','ePDMS','EC有效场景'],noise)}</details></section></main></html>'''
 dest=W/'doc/work-output/1102-navsim_v2_epdms_evaluation/navsim_v2_epdms.html';dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():
  history=ROOT/'resources/report_history';history.mkdir(parents=True,exist_ok=True);import shutil;shutil.copy2(dest,history/(datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.html'))
 dest.write_text(body);atomic(ROOT/'resources/REPORT_LATEST.json',dict(status='NV2_REPORT_ACCEPTED' if accepted else 'NV2_REPORT_IN_PROGRESS',time=stamp(),report=ref(dest),accepted=bool(primary_accepted),CEM_supplement_accepted=bool(accepted),reporting_role='NON_CEM_PRIMARY_CEM_SUPPLEMENT_AND_TWO_OLD_ORACLES',oracle_accepted=(ROOT/'oracle_two/ACCEPTANCE.json').exists()));print('REPORT_WRITTEN',dest,flush=True)
if __name__=='__main__':main()
