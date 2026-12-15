"""Check complete all-seed coverage and summarize frozen diagnostic comparisons."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from html import escape
import os
from paths import *
from analyze import diagnostic,detail

def quantify():
    d=diagnostic(); assert set(d)==set(TOKENS)
    first=read(WORK/"acceptance.json")
    old={r["token"]:r for r in first["rows"]}
    funnel=Counter()
    for t,row in old.items():
        if row["label"] not in ("A1","A2"):continue
        seen=set()
        for p in (WORK/"requests"/t).glob("*/request.json"):
            text=read(p)["text"]
            if text is None or text in seen:continue
            seen.add(text)
            receipt=read(p.with_name("decision.json"))
            funnel["texts"]+=1
            funnel["main_pass"]+=receipt["rows"][0]["pass"]
            funnel["accepted"]+=receipt["status"]=="accepted"
    counts=defaultdict(Counter); new_pairs={}; accepted_controls=[]; gate=[]; details=[]
    def add_pair(token,tag):
        directory=RUN/"jobs"/token/tag
        new_pairs.setdefault(token,[]).append({"variant":tag,
            "request":str((directory/"request.json").relative_to(PHASE)),
            "inference":str((directory/"inference.json").relative_to(PHASE)),
            "score":str((directory/"score.json").relative_to(PHASE)),
            "baseline":str((RUN/"jobs"/token/"original"/"inference.json").relative_to(PHASE)),
            "phase1_status":old[token]["status"]})
    for t,val in d.items():
        card=read(PHASE/"cards"/f"{t}.json")
        a=counts[val['axis']]
        a['scenes']+=1
        a['comparable']+=val['valid']
        a['stable']+=val['stable']
        a['all_target_vs_original']+=all(x['response_m'] is not None and x['response_m']>0 for x in val['target']['rows'].values())
        a['all_target_vs_control']+=val['valid'] and min(val['difference_m'])>0
        a['target_accepted']+=val['target']['accepted']
        a['paraphrase_accepted']+=val['control']['accepted']
        if val['target']['accepted']:add_pair(t,"target")
        if val['control']['accepted']:accepted_controls.append(t)
        length_diff=val['target']['token_count']-val['control']['token_count']
        assert abs(length_diff)<=1
        if length_diff==0:assert val['target']['mrope_anchor']==val['control']['mrope_anchor']
        path=RUN/"jobs"/t/"previous_main_fail"/"score.json"
        if path.exists():
            other=read(path); assert not other["runs"][str(MAIN_SEED)]["pass"]
            gate.append({"token":t,"other_passes":sum(rr['pass'] for rr in other['runs'].values())})
        details.append({"token":t,"axis":val['axis'],"delta_tokens":length_diff,"stable":val['stable'],
                        "target_control_m":val["difference_m"],"score":val["target"]["mean"]*100,
                        "accepted":val['target']['accepted']})
    sensitivity_token="26c7d824277759fa"
    exact=detail(sensitivity_token,"exact_control")
    goal=d[sensitivity_token]["target"]
    assert exact["token_count"]==goal["token_count"] and exact["mrope_anchor"]==goal["mrope_anchor"]
    sensitivity=[goal["rows"][str(s)]["response_m"]-exact["rows"][str(s)]["response_m"] for s in SEEDS]
    action_rows=[v for entry in d.values() for v in entry["target"]["rows"].values()]
    common_horizon={key:median(v[key] for v in action_rows) for key in
                    ("native_max_4s_m","submitted_max_4s_m","simulated_max_4s_m","simulated_max_8points_m")}
    arms={}
    for arm in ('free','guided'):
        arms[arm]={}
        for t in read(RUN/"selection.json")['tokens']:
            variants={}
            for i in (1,2):
                name=f"{arm}{i}"; data=detail(t,name)
                variants[name]=data
                if data['accepted']:add_pair(t,name)
            arms[arm][t]=variants
    probe={}
    for t in TOKENS[:4]:
        result=read(RUN/"probe"/f"{t}.json")
        assert all(s['score']==0 for s in result['controls']['original'].values())
        assert all(s['score']>0 for s in result['controls']['full'].values())
        probe[t]={k:{"n_seeds":sum(x['pass'] for x in v['runs'].values()),"accepted":v['accepted'],
                     "mean":sum(x['metrics']['score'] for x in v['runs'].values())/3}
                  for k,v in result["sites"].items()}
    result={"first_phase":{k:first[k] for k in ['labels','outcomes','accepted_pairs']},
            "distinct_logs":len({case_for(t)["scoring"]["log_name"] for t in TOKENS}),
            "exact_length_sensitivity":{"token":sensitivity_token,"difference_m":sensitivity},
            "common_horizon_median_m":common_horizon,
            "counts":counts,"details":details,"arms":arms,"gate":gate,"probe":probe,"phase1_funnel":funnel,
            "controls_passing":accepted_controls,"new_pairs":new_pairs,
            "newly_rescued":[t for t in new_pairs if old[t]['status']!='accepted']}
    write(RUN/"summary.json",result)
    write(RUN/"validated-pairs.json",{"note":"Only semantically corrected text. Controls and activation probes are separate.",
                                     "scenes":new_pairs,"new_to_phase1":result["newly_rescued"]})
    return result

def render(r):
    from publish import link,table
    count=r['counts'];gate=r['gate'];axis_names={'longitudinal':'纵向','lateral':'横向'}
    def fmt(x):return '未到达' if x is None else f'{x:+.3f}'
    totals_table=table(('动作目标','场景','三种子同向且超出同义对照','目标句配对通过','同义句配对通过'),[
        (axis_names[k],v['scenes'],v['stable'],v['target_accepted'],v['paraphrase_accepted']) for k,v in count.items()])
    cases_table=table(('场景','目标','三种子相对同义句的目标位移（m）','校正后均分','动作验收'),[
        (link(PHASE/'cards'/f"{v['token']}.json",v['token']),axis_names[v['axis']],
         ' / '.join(fmt(x) for x in v['target_control_m']),f"{v['score']:.2f}",'通过' if v['accepted'] else '未通过') for v in r['details']])
    n_arms=len(r['arms']['free'])
    arm_table=table(('场景','自由迭代两轮三种子均分','目标卡两轮三种子均分'),[
        (t,*[' / '.join(f"{v['mean']*100:.2f}"+(' ✓' if v['accepted'] else '') for v in r['arms'][a][t].values()) for a in ('free','guided')])
        for t in r['arms']['free']])
    sites=[k for k in next(iter(r['probe'].values())) if k!='identity']
    probe_table=table(('层与末位置','达到配对门槛','通过的场景×种子数','平均 PDMS（0–100）'),[
        (s,sum(v[s]['accepted'] for v in r['probe'].values()),sum(v[s]['n_seeds'] for v in r['probe'].values()),
         f"{sum(v[s]['mean'] for v in r['probe'].values())/len(r['probe'])*100:.2f}") for s in sites])
    counts=Counter(x['other_passes'] for x in gate)
    arm_wins={arm:sum(any(v["accepted"] for v in variants.values()) for variants in cases.values())
              for arm,cases in r["arms"].items()}
    funnel=r['phase1_funnel']
    n_equal=sum(v['delta_tokens']==0 for v in r['details'])
    feedback_rows=[]
    for t in ("c20bc41afe0d564e","8eb1bf4722515ad3","532e5fee19875265","5a3a2051d2275c10","f93f2bdd92cb5acc"):
        for tag,title in (("original","原文"),("paraphrase","同义句"),("target","目标句")):
            sample=read(RUN/"jobs"/t/tag/"score.json")["runs"][str(MAIN_SEED)]
            f=sample["feedback"]
            event=min((x for x in sample["simulated_events"].values() if x is not None),default=None)
            feedback_rows.append((t,title,f'{f["arc_m"][-1]:.3f}',f'{f["min_margin_m"]:+.3f}',
                                  f["offroad_frames"],"—" if event is None else f"{event:.1f}",
                                  f'{sample["metrics"]["score"]*100:.2f}'))
    feedback_table=table(("场景","文本","4 秒路程 m","最小角点余量 m","越界帧数","首次安全事件 s","PDMS"),feedback_rows)
    horizons=r["common_horizon_median_m"]
    return f"""<section id="phase2"><h2>第二阶段 · 同长度文本的动作响应</h2>
<p class="lead">在 16 个诊断场景中，{sum(x['stable'] for x in count.values())} 个在三个动作种子上都比原文及同义对照更接近预定动作方向。本阶段在一期未通过的场景中新增 {len(r['newly_rescued'])} 个有效文本配对场景。与一期按场景去重后，累计 {r['first_phase']['accepted_pairs']+len(r['newly_rescued'])}/126。</p>
<p>第一阶段最终 A 类为 126 个，25 个有通过稿。按场景及校正文全文去重、计入校正冒烟后，{funnel['texts']} 份文本中 {funnel['main_pass']} 份通过主种子，{funnel['accepted']} 份通过最终复验。</p>
{totals_table}<p>先按原图和历史固定方向，再比较原文、同义对照、单因素校正文。每份均使用三个原始动作噪声。{n_equal}/16 对目标句与同义句的实际 token 数完全相等。剩余一对相差一个 token，另测严格等长且动作 anchor 相同的同义句，三个种子的目标方向差值仍为负。动作响应取三个种子均为正的严格符号判定，微小方向变化的实际大小见下表。通过配对仍须满足正式 PDMS 和安全门槛。场景按一期现象目的抽样，16 个 token 来自 {r["distinct_logs"]} 条日志。</p>
<details><summary>16 个场景的效应量与目标卡</summary>{cases_table}<p>顺序 20261121 / 20261122 / 20261123。纵向正值表示四秒累计路程缩短。横向正值为沿原轨迹首次事件前一帧所在累计路程处、向目标一侧的位移。以该时刻基线车头方向定左法线，未到达共同路程的候选记缺测。相对原文结果、同路程航向和边界余量见逐种子诊断。</p></details>
<h3>连续反馈与等预算校正</h3><p>在 {n_arms} 个诊断入选场景上，自由迭代救回 {arm_wins['free']} 个、目标卡加连续反馈救回 {arm_wins['guided']} 个。两种方法每场景均有两个新版本、每版三个动作调用。两名复核者在场景间交换分支角色，每个分支只查看自己的第一轮结果。表中勾号表示通过配对。共用的诊断成本单列。样本小，编辑内容与编辑者均可能影响结果。</p>{arm_table}
<p>前车停住的 c20bc4… 中，原文主种子走了 4.54 m，同义句 4.40 m，停车校正文 2.51 m。
货车横穿的 8eb1bf… 中，同义句和停车校正文分别走了 10.605 和 10.593 m，最差角点仍在可行驶区域外。
f93f2b… 的目标句比同义句少走约 0.75 m，但主种子仍于 2.7 秒碰到同一个行人，接触仍持续 14 帧。</p>
<details><summary>五个案例的主种子动作、安全余量与分数</summary>{feedback_table}
<p>余量取整个时域的最差角点，负值表示侵入评测区域边界。在责任碰撞场景中，即使路面余量为正，仍可能与目标对象接触。</p></details>
<p>原生轨迹取 0.1–4.0 s，八个提交点为 0.5–4.0 s，实际模拟按 0.1 s 采样。同时保存原事件前的同路程横向偏移、速度、各帧四角到评分地图可行驶区域并集的有符号余量、最大侵入及越界帧数。责任碰撞使用各原种子首次责任事件的同一对象，跟踪逐帧车体间距与接触帧数。几何量用于修正方向，最终验收读取正式模拟评分。</p>
<p>针对单因素稿相对原文的 48 个配对，按轨迹取最大平面位移，再对配对取中位数。原生 40 帧为 {horizons["native_max_4s_m"]:.3f} m，同频模拟 40 帧为 {horizons["simulated_max_4s_m"]:.3f} m；八个提交点为 {horizons["submitted_max_4s_m"]:.3f} m，同八个时刻模拟为 {horizons["simulated_max_8points_m"]:.3f} m。</p>
<h3>主种子筛选的漏检检查</h3><p>在这 16 个场景里，有 {len(gate)} 个存在一期主种子未通过版本，各取其最早一版补齐验证。另外两个种子均通过 {counts[2]} 份，仅一个通过 {counts[1]} 份，均未通过 {counts[0]} 份。该样本按场景挑选，不能外推全部初筛失败版本。</p>
<h3>单位置表征置换</h3><p>在四个一期三种子稳定正例上，保留原文 token、位置编码和动作噪声。在原文的一个末端位置，以同场景已验收校正文对应位置的 block 输出置换第 16 或 24 层原输出。各位置单独运行；content_end 指结束符前的内容 token，可能是标点。原向量回填逐点复现原动作，全文校正对照逐点复现通过动作。此处的结果限于这些层、位置和样本。</p>{probe_table}
<details><summary>复核入口</summary><p>{link(RUN/'summary.json','第二阶段汇总')} · {link(RUN/'diagnosis.json','逐种子诊断')} · {link(RUN/'validated-pairs.json','通过文本与三种子轨迹索引')} · {link(PHASE/'RUN.md','方法与重放入口')}</p></details></section>"""
if __name__=="__main__":
    result=quantify()
    with __import__("batch_contract").atomic(RUN/"section.html") as tmp:tmp.write_text(render(result))
