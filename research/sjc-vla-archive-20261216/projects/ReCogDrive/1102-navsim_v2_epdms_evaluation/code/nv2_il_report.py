"""Merge original IL/RL baselines into the existing independent v2 report."""
from nv2_il_common import *
import html,re,shutil

def main():
 setup('IL_report');check_code()
 import nv2_report
 nv2_report.main()
 from nv2_report import table
 path=W/'doc/work-output/1102-navsim_v2_epdms_evaluation/navsim_v2_epdms.html';body=path.read_text();rows=[];intervals=[];components=[];noise=[];decision=read(IL/'resources/TRAIN_DECISION.json') if (IL/'resources/TRAIN_DECISION.json').exists() else None;accepted=(IL/'ACCEPTANCE.json').exists()
 labels=[('TEST','单阶段测试集','12,146'),('TRAIN','训练子集','85,813'),('TUNE','验证集','17,475'),('NAVHARD','两阶段navhard','225组／5,912观测')]
 for pop,label,count in labels:
  p=IL/f'audit/{pop}/COMPLETE.json';baseline=read(ROOT/f'summary/{"NAVHARD_TWO_STAGE" if pop=="NAVHARD" else pop}/COMPLETE.json')['mean5']['BASE']
  if p.exists():
   d=read(p);rows.append([label,count,f'{d["RL"]:.4f}',f'{d["IL"]:.4f}',f'{d["delta"]:+.4f}']);intervals.append([label,d['collection_sessions'],'['+', '.join(f'{v:+.4f}' for v in d['session_bootstrap_95CI'])+']'])
   for k,title in [('no_at_fault_collisions','NC'),('drivable_area_compliance','DAC'),('driving_direction_compliance','DDC'),('traffic_light_compliance','TLC'),('time_to_collision_within_bound','TTC'),('ego_progress','EP'),('lane_keeping','LK'),('history_comfort','HC'),('two_frame_extended_comfort','EC')]:
    a=d['metrics']['RL'][k];b=d['metrics']['IL'][k];components.append([label,title,f'{100*a:.3f}',f'{100*b:.3f}',f'{100*(b-a):+.3f}'])
   s=read(IL/f'summary/{pop}/COMPLETE.json');noise.extend([[label,r['noise'],f'{r["ePDMS"]:.4f}'] for r in s['rows']])
  else:rows.append([label,count,f'{baseline:.4f}','未触发' if decision is not None and not decision['run_train'] and pop in ['TRAIN','TUNE'] else '计算中','—'])
 if all((IL/f'audit/{p}/COMPLETE.json').exists() for p in ['TRAIN','TUNE']):
  parts=[read(IL/f'audit/{p}/COMPLETE.json') for p in ['TRAIN','TUNE']];n=sum(d['scenes'] for d in parts);total={k:sum(d['scenes']*d[k] for d in parts)/n for k in ['IL','RL','delta']};rows.insert(3,['完整训练侧（回测）',f'{n:,}',f'{total["RL"]:.4f}',f'{total["IL"]:.4f}',f'{total["delta"]:+.4f}'])
  p=IL/'summary/FULL_TRAIN/COMPLETE.json'
  if not p.exists():atomic(p,dict(status='COMPLETE_NV2_IL_AGGREGATED_TRAIN_SIDE',time=stamp(),scenes=n,mean5=total,source_populations=[ref(IL/f'audit/{q}/COMPLETE.json') for q in ['TRAIN','TUNE']],training_backtest_not_independent_test=True),True)
 section='<section id="il-rl"><h2>原始IL与RL权重：同一v2口径直接比较</h2><p>两者均为未加表征修复、路由或外挂评分器的原始模型，共用当前前视、车辆状态和逐场景S0—S4；IL使用自己的投影及动作头，不读取RL的投影后表征。新指标未用于调权重。</p>'+table(['评价范围','覆盖','RL Base','IL Base','IL相对RL'],rows)+'<p>训练子集与验证集单列；完整训练侧是二者按场景数加权的103,288例回测，不能当作独立泛化集。</p>'
 if decision:
  section+='<p><b>训练侧触发规则：</b>'+('IL完整单阶段TEST高于RL，已按预定规则扩展完整训练子集与验证集五噪声评价。' if decision['run_train'] else 'IL完整单阶段TEST没有高于RL，因此训练侧未触发，未追加训练侧计算。')+'两阶段没有另行编造训练切分。</p>'
 if (IL/'audit/TEST/COMPLETE.json').exists():
  test=read(IL/'audit/TEST/COMPLETE.json');primary=read(ROOT/'main_no_cem/summary/TEST/COMPLETE.json')['mean5']['MAIN_FRONT']
  if test['IL']>primary:section+=f'<p>原始IL在本次v2测试上也高于当前RL基模训练的修复模型（{primary:.4f}）。因此“修复相对RL有增益”不能替代“优于原始IL”的比较。这里没有把RL上构建的专家或选择器移植到IL，也没有根据v2重新调参。</p>'
 accounting=IL/'resources/SCORE_ACCOUNTING.json'
 if accounting.exists():
  a=read(accounting);rr=next(r for r in a['rows'] if r['population']=='TEST');ec=next(r for r in rr['terms'] if r['term']=='EC')
  section+=f'<p>在已实现总分的代数对账中，TEST的EC项贡献差为{ec["delta"]:+.4f}分，其余加权项合计{rr["delta"]-ec["delta"]:+.4f}分，共{rr["delta"]:+.4f}分。它帮助解释新指标为何改变排序，但不是将EC单独替换后的因果效果。</p><details><summary>总分精确对账：已含四个乘法惩罚</summary>'+table(['范围','加权项','RL实际贡献','IL实际贡献','差值'],[[r['population'],t['term'],f'{t["RL"]:.4f}',f'{t["IL"]:.4f}',f'{t["delta"]:+.4f}'] for r in a['rows'] for t in r['terms']])+'<p>每一项均乘各自模型的NC×DAC×DDC×TLC，再除官方有效权重和；所有项相加精确恢复对应真实ePDMS。乘法项变化会同时影响各项，不能把本表当成互相独立的原因贡献。两阶段涉及乘积与权重，未套用此单阶段分解。</p></details>'
 if intervals:section+='<details><summary>配对区间、五噪声及分项</summary>'+table(['评价范围','采集会话','IL−RL会话95%区间'],intervals)+table(['评价范围','噪声','IL ePDMS'],noise)+table(['评价范围','分项','RL均值','IL均值','差值'],components)+'<p>区间按采集会话整体重采样4,000次，固定已发布权重及五噪声，不代表训练种子不确定性。分项是描述性观察均值，不是总分的可加贡献；两阶段仍按官方组内权重和乘积聚合。</p></details>'
 section+='<details><summary>复用与独立验收</summary><p>IL发布权重SHA256：<code>'+read(IL/'resources/MODEL.json')['checkpoint']['sha256']+'</code>。已有1010原始IL五噪声TEST轨迹经DSW原图和真实16卡重放核对后复用，只重算v2规则。旧训练缓存仅S0；若触发训练侧，补齐S1—S4。navhard新观测重新执行普通原图VLM与原始IL，评分使用原有v2缓存。全部IL自己的相邻EC、第一阶段终点权重及两阶段聚合重新计算，未沿用RL的政策相关项。两阶段两个评分分片工程中断后，以相同代码、四进程从保存点接续；完整覆盖和官方公式另行验收，不排除失败场景。证据在<code>il_baseline/</code>；这仍是独立v2评价任务，不计入任何实验批次。</p></details></section>'
 body=body.replace('<section id="one">',section+'<section id="one">',1).replace('<a href="#one">','<a href="#il-rl">原始IL／RL比较</a><a href="#one">',1).replace('冻结单前视模型与旧专家库的 NAVSIM v2 复评','原始IL／RL与表征修复的 NAVSIM v2 复评').replace('>Base<','>RL Base<').replace('原始 Base','原始 RL Base')
 if (IL/'audit/TEST/COMPLETE.json').exists():
  d=read(IL/'audit/TEST/COMPLETE.json');lead=f'<p class="lead">原始权重单阶段TEST：RL {d["RL"]:.4f} → IL {d["IL"]:.4f}（{d["delta"]:+.4f}）；表征修复模型另列。</p>';body=body.replace('<p><b>汇报定位：</b>',lead+'<p><b>汇报定位：</b>',1)
 ids=re.findall(r'\bid="([^"]+)"',body);assert len(ids)==len(set(ids)) and not set(re.findall(r'href="#([^"]+)"',body))-set(ids);history=ROOT/'resources/report_history'/('IL_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'.html');shutil.copy2(path,history);path.write_text(body)
 r=read(ROOT/'resources/REPORT_LATEST.json');r.update(time=stamp(),report=ref(path),original_IL_accepted=accepted);atomic(ROOT/'resources/REPORT_LATEST.json',r)
 if accepted:
  replay=IL/'resources/OFFICIAL_AGGREGATION_REPLAY.json';assert read(replay)['status']=='PASS_NV2_IL_FULL_TEST_AND_PCL_OFFICIAL_AGGREGATION_REPLAY'
  p=ROOT/'CLOSEOUT.json';old=read(p);backup=IL/'resources/PREVIOUS_V2_CLOSEOUT.json'
  if not backup.exists():atomic(backup,old,True)
  old.update(time=stamp(),report=ref(path),original_IL=ref(IL/'ACCEPTANCE.json'));atomic(p,old);atomic(IL/'CLOSEOUT.json',dict(status='COMPLETE_NV2_ORIGINAL_IL_MERGED_REPORT',time=stamp(),acceptance=ref(IL/'ACCEPTANCE.json'),official_aggregation_replay=ref(replay),report=ref(path),independent_task_not_research_batch=True,nodes_and_residents_retained=True),True)
 print('IL_RL_MERGED_REPORT',accepted,path,flush=True)

if __name__=='__main__':main()
