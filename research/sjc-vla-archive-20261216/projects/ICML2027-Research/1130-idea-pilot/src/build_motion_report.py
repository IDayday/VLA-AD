"""Build the Chinese research decision report from the locked experiment receipts."""
import argparse
from datetime import datetime,timezone
from html import escape
import json
from pathlib import Path
import numpy as np
from jinja2 import Environment,FileSystemLoader,StrictUndefined,select_autoescape

TASK=Path(__file__).resolve().parents[1]
PROJECT=TASK.parent
PUB=PROJECT/"doc/work-output/1130-idea-pilot"
REL="../../../1130-idea-pilot/"


def read(path):return json.loads((TASK/path).read_text())
def link(path,title):return f'<a href="{REL}{escape(path,quote=True)}">{escape(title)}</a>'
def web(url,title):return f'<a href="{escape(url,quote=True)}">{escape(title)}</a>'
def mean(x):return x["mean"]
def number(x,n=2):return f"{float(x):,.{n}f}"
def ci(x,n=2,sign=False):
    fmt=(lambda a:f"{a:+.{n}f}") if sign else (lambda a:f"{a:.{n}f}")
    return f"{fmt(x['mean'])} [{fmt(x['ci95'][0])}, {fmt(x['ci95'][1])}]"
def para(t,css=""):return f'<p class="{css}">{t}</p>'
SUBSECTIONS={"无法判断时，给出两套相反的物理见证":"witnesses",
             "还原全部标签要问多少次":"accounting",
             "完整环境在线实测，四探测的固定成本":"online",
             "只读取整场成败的前瞻在线验证":"binary",
             "在自然交通中寻找有分歧的候选":"natural-risk",
             "单辆真实交通体是否接触":"natural-actor"}
def h(t):
    anchor=SUBSECTIONS.get(t)
    return f'<h3 id="{anchor}">{t}</h3>' if anchor else f"<h3>{t}</h3>"
def detail(t,body):return f"<details><summary>{t}</summary><div>{body}</div></details>"
def fig(path,alt,cap):return f'<figure><img src="assets/{path}" alt="{escape(alt,quote=True)}"><figcaption>{cap}</figcaption></figure>'
def table(headers,rows,left=(0,),bold=()):
    def cell(tag,k,v):return f'<{tag} class="{"text" if k in left else "num"}">{v}</{tag}>'
    hd="".join(cell("th",k,v) for k,v in enumerate(headers));body=""
    for i,row in enumerate(rows):body+=f'<tr class="{"primary" if i in bold else ""}">'+"".join(cell("td",k,v) for k,v in enumerate(row))+"</tr>"
    return '<div class="table"><table><thead><tr>'+hd+'</tr></thead><tbody>'+body+"</tbody></table></div>"

def prior_section():
    return para("本课题的研究单位是同一交通状态中的一组驾驶候选。已有工作分别覆盖了同图历史反事实、隐含几何反演、候选碰撞预测和主动询问。下表列出最接近的部分。")+table(
        ["已有研究","已经解决的部分","本项目需要另外证明的部分"],[
        [web("https://proceedings.mlr.press/v100/chou20a.html","Chou 等，CoRL")+" · "+web("https://journals.sagepub.com/doi/10.1177/02783649231170893","Blindfolded Traveler，IJRR"),"由安全／失败轨迹恢复兼容约束，利用已走过的扫掠区域和接触假设推断新路径风险。","同一当前图、主动设定交通速度、成组 VLA 候选。事先锁定部分标签，并验证节省的真实评分及对视觉学生的作用。"],
        [web("https://arxiv.org/html/2609.27247","Counterfactual Memory Audit")+" · "+web("https://doi.org/10.1016/j.mlwa.2026.100998","Interventional-twin audits"),"同一当前观察下交叉执行冻结动作。隐藏物理量相异，训练与检验读取后续运动证据的路线选择器。","稀疏标准探测能否给大量不同驾驶计划生成可复核的正、负或未确定标签。"],
        [web("https://arxiv.org/abs/2002.05700","BADGR")+" · "+web("https://dont-risk-it-planner.github.io/","DRIP"),"从真实事件学习候选相关的风险，或预测随轨迹变化的距离分布。","相同当前传感器、相同可执行候选与反馈预算下，与逐条训练的候选碰撞预测器直接比较。"],
        [web("https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b3ea354dbda9579b4e134421bab6449-Abstract-Conference.html","MPA，NeurIPS 2025")+" · "+web("https://proceedings.mlr.press/v78/das17a.html","Fastron，CoRL"),"MPA 从闭环反事实轨迹训练多步价值模型，选择高效用驾驶候选。Fastron 用主动碰撞查询拟合快速代理。","本工作要解释一条尚未仿真的候选为什么可确定或不可确定，并在相同监督表上逐笔记录节省的真实调用。"],
        [web("https://www.ijcai.org/proceedings/2018/679","Bayesian Active Edge Evaluation")+" · "+web("https://arxiv.org/abs/1010.3091","EC²"),"利用相关的查询结果优先测试昂贵边或尽早确定最优决策。","驾驶标签面向共享交通几何而非独立试验。比较能否恢复整组训练标签，另付多大成本才能只确定最优动作。"],
        [web("https://papers.nips.cc/paper/2020/hash/294e09f267683c7ddc6cc5134a7e68a8-Abstract.html","CoDA，NeurIPS 2020")+" · "+web("https://arxiv.org/abs/1707.01495","Hindsight Experience Replay"),"利用局部独立动力学生成反事实训练经验，或用已实现的轨迹重新标注多个目标。","在探测只给出二元成败、场景几何尚有多种解释时，明确一条未经执行的新 VLA 轨迹是否还有相反的物理见证。"],
        [web("https://research.nvidia.com/labs/av-applied-research/projects/clutch/","Clutch")+" · "+web("https://arxiv.org/html/2611.30637","SWEEP-Bench"),"用驾驶后果选择思维链分支，以及在多速度运动中训练和比较 VLA 与光流。","明确哪些候选反馈可以搬用、哪些必须补问，以及受控收益能否迁移到自然 VLA 决策。"]],left=(0,1,2))+para(
        "组内的 ReCogDrive 投稿研究冻结生成器中的表征修复与路由。这里使用新的受控交通干预与原生 Qwen、Alpamayo 轨迹。已投论文的成绩没有计入本研究的对照表。"+link("notes/clearance-novelty.md","前案和审稿风险详查")+" · "+link("notes/research-alternatives.md","时序方向查新"),"foot")


def transport_summary(primary,wide,query):
    pop=primary["populations"]["all195"];costs=pop["real_scoring_costs"]
    rows=[]
    for key,title in (("native_il","IL 原生与两种重定时"),("native_rl","RL 原生与一种重定时"),("dense_controls","其余纵向控制"),("all_targets","全部新目标")):
        v=pop["families"][key]["geometry_only"]
        rows.append([title,f'{v["targets"]:,}',f'{v["certified_safe"]:,}',f'{v["certified_contact"]:,}',f'{v["abstain"]:,}',
                     f'{100*v["coverage"]:.1f}%',f'{v["false_contact"]+v["dangerous_false_safe"]}'])
    body=h("四个反馈位能确定哪些新结果")+para("每个状态先有两种速度、两个通用动作的四个真反馈。随后核验 26 个目标菜单项在两个世界的 52 个标签。不同菜单项偶尔对应完全相同的数值控制。认证时只知道干预速度、车道坐标、候选自车轨迹、车体和距离范围。由这些信息一致确定的标签先写盘并锁定哈希，再打开实际物理结果。")
    body+=table(["候选来源","新目标","确定通过","确定接触","未确定","覆盖率","错标"],rows,bold=(3,))+fig(
        "teacher-coverage.png","四次探测后不同候选族的反馈覆盖","比例按世界与候选的组合计算。零错标是本板逐格核验的观察。同一重建里的轨迹彼此相关。")
    qw=query["vla"]["metrics"];qa=query["all"]["metrics"]
    body+=para(f'对于五种 VLA 候选，只使用各自速度世界的两次探测可以确定 {100*mean(qw["same_world_only_fraction"]):.1f}% 的标签。两世界共享几何后为 {100*mean(qw["joint_fraction"]):.1f}%。在直线跟车这一组，把四个探测分别单独推断出来的标签取并集，就达到 {100*mean(qw["any_single_probe_fraction"]):.1f}%。给不同目标提供依据的探测可以不同。')
    wide_f=wide["populations"]["all195"]["families"]["all_targets"]["geometry_only"]
    body+=detail("尺寸边界、真几何和证书适用条件",para(f'最初采用车长 2–9 米、宽 1–3 米、中心距 2–80 米。五例中的实际车长为 9.022 米，所以数学包含关系对这些样本没有先验保证。样本全部保留。把支持放宽到车长 1–15 米、宽 0.5–4.5 米、中心距 0–100 米，全部真实几何均落在范围内，可确定 {wide_f["certified"]:,}/{wide_f["targets"]:,} 格，复核错标 {wide_f["dangerous_false_safe"]+wide_f["false_contact"]} 格。四分之一秒是本项碰撞时钟。插值到 12.5 毫秒时，原有 780 个固定动作结果中有一格新增接触。')+para(link("results/motion-label-transport/wide195/summary.json","宽范围敏感性")+" · "+link("results/world-motion/physics-validation.json","原生物理时钟与边界")))
    body+=h("还原全部标签要问多少次")+para("本次验真实际穷举了全部结果。下面的成本是在封存结果按查询顺序逐次开放时，计算每个状态需要访问多少次反馈。一次调用只返回一个世界、一条候选的接触结果。先做四次标准探测，最多再问四个能区分剩余几何的候选，最后补查每个未决标签。从零开始的穷举只运行数值互异的目标。另按对基线有利的口径计算，凡与源动作相同的目标均免费。稀疏方法的四次初始探测照常计费。")
    accounting=read("results/delivery-audit/target-accounting.json")["initial195"]
    unique=accounting["totals"]["all_targets"]
    body+=para(f'原板的 10,140 个目标世界／菜单格中，有 {unique["also_a_source"]} 格与源动作数值相同。若只看与源动作互异且目标内部去重的真正新反馈，几何规则确定了 {unique["certified_unique_nonprobe"]:,}/{unique["direct_with_source_credit"]:,} 项，零错标。五个 Qwen 及其重定时候选均未与源探测重合。')
    costrows=[]
    for k,n in (("native_vla","5 个 VLA 候选"),("all_targets","26 个混合候选")):
        x=costs[k];y=x["by_budget"]["4"];b=x["deduplicated_exhaustive_target_calls"]["mean"]
        direct=accounting["totals"][k]["direct_from_zero"]/accounting["cases"]
        z=y["maximum_split"]["including_four_probe_calls_per_case"];costrows.append([n,number(direct),number(b),number(mean(y["fixed_order"]["including_four_probe_calls_per_case"])),number(mean(y["random_order"]["including_four_probe_calls_per_case"])),ci(z)])
    body+=table(["每个世界的候选数","从零穷举","源重合项免费","按菜单顺序询问","随机顺序","主动询问，含全部补查"],costrows,bold=(1,))
    body+=fig("teacher-query-cost.png","两种候选库完整恢复全部标签时的查询次数","图中逐条评分从零开始。误差线按原始重建聚类重采样。顺序和随机对照也使用相同的几何推断。"+link("results/delivery-audit/target-accounting.json","两种穷举口径的逐案指纹验算"))
    body+=para(f'只按“最大追近距离”形成一个距离阈值，再做中位二分，五候选板平均只用 {mean(qw["scalar_lateral_4_complete_calls"]):.2f} 次，但在 195 个状态中把 {int(query["vla"]["total"]["scalar_lateral_4_false_safe"])} 个真实接触判作通过，另有 {int(query["vla"]["total"]["scalar_lateral_4_wrong"]-query["vla"]["total"]["scalar_lateral_4_false_safe"])} 个反向错误。这个低成本对照显示为什么需要留下“未确定”。')
    body+=detail("只要求选出最优动作时的更便宜基线",para("若无需给每条轨迹补训练标签，可以从名义路程最长的候选开始问，找到足以确定最优动作的反馈即停止。此处全部方法从零个前置探测起算。")+
        table(["目标","两世界各自按进度查","利用共享几何，按进度查","优先均分兼容几何","优先减少决策损失上界"],[[n,ci(r["independent_bestfirst_cold_decision_calls"]),ci(r["joint_bestfirst_cold_decision_calls"]),ci(r["space_split_cold_decision_calls"]),ci(r["regret_query_cold_decision_calls"])] for n,r in (("5 个 VLA 候选",qw),("26 个混合候选",qa))])+para("以上在原板所得最佳物理回报均与逐一穷举一致。简单的几何分裂优先级已经有竞争力。"+link("results/motion-query-controls/all-summary.json","排序、单世界、最佳动作对照")))
    return body


def model_history():
    d=read("results/motion-learning/lean_vla-learned-constant/summary.json")["all_group_oof"]
    a=read("results/motion-learning/lean_vla-learned-constant/online-calibration.json")
    panel=read("results/motion-evidence/summary.json")["raw"]["rl"]["constant"]["all"]
    return detail("为什么没有把“是否调用历史”选为主方法",
        para(f'195 个状态里原生 RL 在两段历史下预测的轨迹平均相差 {mean(panel["mean_native_plan_xy_dist_m"]):.2f} 米。按各自历史使用原生计划，相对重复当前帧的收益是 {ci(panel["matched_minus_repeated_m"],2,True)} 米，相对同一组两条原生计划中最好的共同用法则是 {ci(panel["matched_minus_best_fixed_m"],2,True)} 米。')+
        para(f'用 Qwen 末层和原生轨迹训练动作树，对固定二动作的分组外推相对相同单帧默认是 {ci(d["full_minus_default_pp"],2,True)} 点。给半数状态调用时序专家，四格信息门比同预算随机分配多 {ci(d["budgets"]["0.5"]["designs"]["moment_price"]["minus_random_pp"],2,True)} 点。38 个开发未见状态上的成对快慢排序达到 86.8%，只给单侧视频时快慢正确率为 60.5%。')+
        para("再把“不同过去、同一未来”的样本加进训练，去除早期位移捷径。在新的 73 个晚近变速重建上，原生菜单得分为 61.44。同信息、同容量的普通混合训练为 61.02，差 +0.42 [−1.38, 2.02]。纯 RGB 目标跟踪和三路光流树更高。")+
        para(link("results/motion-within-pair/README.md","单世界读出与泄漏检验")+" · "+link("results/motion-factor/README.md","两轴训练和冻结新域确认")+" · "+link("results/motion-learning/lean_vla-learned-constant/online-calibration.json","真实阈值与预定预算")))


def student_summary():
    s=read("results/motion-certificate-student/evaluation/all-constant.json")["il3"]["unfit34"]
    z=read("results/motion-certificate-student/evaluation/all-late.json")["il3"]["unfit34"]
    body=h("这些标签教出的视觉评分器")+para("每个受训状态的权重相同。输入只含当前车载检测、自车运动、单世界速度读数和候选路径。所有学生共用同结构和初始化的候选接触预测树。用证书再补查，完整训练表逐格等于直接穷举的真值。另用同样多的付费标签随机抽候选，独立拟合八次，在同一测试状态上配对比较。")
    rows=[]
    for title,p in (("匀速，新道路",s),("晚近变速，新道路",z)):
        m=p["methods"];rows.append([title,str(p["cases"]),number(mean(m["four"]["score"])),number(mean(m["free"]["score"])),number(mean(m["complete"]["score"])),number(mean(m["random_mean"]["score"])),ci(m["complete"]["minus_random_mean_pp"],2,True)])
    return body+table(["IL 三选一","状态数","仅 4 探测","4 探测＋确定标签","恢复全表","同花费随机标注","全表减随机（点）"],rows)+para(
        "这两组测试都排除了参与拟合的重建。分母较小，学生的收益差随场景组变化。目前最可靠的是生成相同监督所需的查询数。"+
        link("results/motion-certificate-student/training-audit.json","相同训练表验证")+" · "+link("results/motion-certificate-student/evaluation/all-late.json","学生全部预算及风险误差"),"foot")


def base_external():
    return h("真实 NAVSIM 日志的外部检验")+para("128 个 NAVTEST 场景覆盖 44 个完整行程。每例用官方 v1.1 评分流程独立评价三条新候选，分别为重复当前画面的原生 Qwen 计划、同路径平滑减速计划和全部真实历史的原生 Qwen 计划。全部动作选择在查看这次官方得分前锁定。")+table(
        ["策略","NAVSIM PDMS","相对重复当前图原计划"],[
        ["重复当前图的原生 Qwen", "87.173","基准"],["始终执行同路径平滑减速","75.929","−11.244"],
        ["读取真实历史的原生 Qwen","89.550","+2.378 [+0.451, +4.763]"],["同菜单的时序动作树","87.465","+0.293 [−0.697, +1.965]"],
        ["用四次探测学出的净空模型，仅在预定前车域修改","86.901","−0.271 [−0.611, 0.000]"]],bold=(2,))+\
        para("全体 128 场景中，减速相对原计划改善 10 例、持平 12 例、退步 106 例。真实视频提高了原生驾驶器的平均得分。从合成跟车中学习制动机会的选择器，在这批自然交通日志上未能重现这一优势。"+
             link("results/navsim-motion-transfer/summary.json","主策略逐项结果")+" · "+link("results/navsim-motion-transfer/summary-clearance.json","完整 16 种净空对照")+" · "+link("results/navsim-motion-transfer/acceptance.json","384 次官方调用验收"))


def append_stage_content(ctx,final):
    path=TASK/"results/report-sections.json"
    if not path.exists():
        if final:raise RuntimeError("Fresh transfer sections not written")
        ctx["external_results"]+=para("新距离、横向车道及独立自然候选库仍在独立核验。","foot")
        return
    extra=read("results/report-sections.json")
    other_logs=detail("其他自然日志验证，128 个 NAVTEST 场景和 160 个 TUNE 场景",ctx["external_results"]+extra.get("tune",""))
    ctx["external_results"]=extra.get("fresh","")+extra.get("natural","")+other_logs
    ctx["main_results"]=extra.get("symbolic","")+ctx["main_results"]+extra.get("additional","")
    ctx["replication"]+=extra.get("forks","")
    if final and not extra.get("complete"):raise RuntimeError("Required final evidence is still open")


def build(final):
    primary=read("results/motion-label-transport/summary.json");wide=read("results/motion-label-transport/wide195/summary.json")
    query=read("results/motion-query-controls/all-summary.json")
    dep=read("results/motion-evidence/physical-fixed.json")["constant"]["h4"]["all"]
    example=table(["真实执行的前车世界","自车继续","自车让行"],[["0.5 m/s 慢车","2.75 秒接触，计 0 米","通过，14.88 米"],["4.5 m/s 快车","通过，26.61 米","通过，14.88 米"]])
    ex=(para("把这四个结果交给标签教师，初始 4,368 个粗几何格只剩 728 个。它仍无法确定真实车距，兼容车距覆盖 15–31 米，却已经能判出 52 个新目标中的 36 个通过、2 个接触。其余 14 个留待核验。该例的完整真值已预先穷举并封存。按主动策略顺序开放其中 9 个局部反馈，即可恢复这张表。")+
        fig("teacher-waymo-candidates.png","慢车、快车两行与五条 Qwen 候选的未查三态结果","上图只列 5 条 Qwen 候选，共 10 个新标签。两个原生动作头分别以同一当前图生成基础轨迹，IL 再产生两种重定时，RL 再产生一种。"))
    nav=[("summary","研究判断"),("example","一个真实渲染样例"),("method","方法与假设"),("cohort","场景与评分"),("evidence","数据与决策结果"),("transfer","独立迁移与自然驾驶"),("novelty","最近工作"),("decision","投入判断"),("replication","材料与复核")]
    checks=para("原生环境验证覆盖 8 个输入哈希选中的重建、32 个完整环境分支和 472 个物理步。上游运动、前景接触、背景接触和路线终止均与独立回放逐项核对。另一组 4 个留出重建用真实相机每 0.5 秒重新决策，32 个回合共 442 个原生步。每种策略仅 8 个世界回合。"+
        link("results/world-motion-env/controlled-summary-4s.json","完整物理回放")+" · "+link("results/world-motion-env/replan/validated-native.json","重规划验收"))
    ctx={"nav":nav,"evidence_root":REL,"example_table":example,"example_transfer":ex,
        "verdict":"值得继续投入的题目是用少量反事实试探，为驾驶 VLA 的整组候选生成可复核的训练监督。当前最清楚的收益是减少需要向评分器单独询问的次数。",
        "highlights":[("467 / 690","两块验证板中可证的 Qwen 候选标签"),("223 / 223","余下每格均有两套相反物理见证"),("10 → 6.15","新车距板恢复完整前车标签的平均调用")],
        "headline_text":para("54 个新跟车状态和 15 个路口状态合计来自 31 个不同重建。每个状态有两个速度世界、五条 Qwen 候选，其中两条由真实 IL、RL 动作头直接生成，三条沿用其路径改变行驶节奏。共 690 个要回答的问题。四次标准试探后，467 项已有唯一物理结论，逐项核验零错。余下 223 项都找到了两套能复现相同探测反馈、却令目标轨迹结果相反的布局。")+para("在 119 个训练状态上，先穷举并封存 6,458 个不同的局部标签。离线按查询顺序开放其中 1,018 项，便还原了同一张混合候选训练表。另用原生环境让每种策略实际发送自己的询问，以量测真实用时。自然日志中，额外标签能改善同预算风险学生的部分指标，保留 Qwen 原生首条仍有更高的驾驶得分。"),
        "method_detail":para("以四分之一秒的原生时钟检查矩形车体。对一个可能距离和车体尺寸的区间，外包框完全避开自车可证该格内全部通过，内含框与自车相交可证全部接触。几何格只要还可能给出已观察到的探测结果，就予以保留。这里的保证限于给定运动规律、几何范围、固定的数值控制和指定交通体。"+
                             link("notes/motion-label-transport.md","冻结的几何与查询协议"))+
             detail("评分器只给整场成功或失败时如何使用同一原理",para("每条数值控制 a 都可以有自己的背景失败 B(a)，例如撞到道路旁边的物体。如果只改变外生前车速度，背景、路线与自车同控轨迹在两世界相同。此时整个窗口的失败是“前车接触 F(w,a,θ) 或背景失败 B(a)”。未见过的 B(a) 可以是真也可以是假。一次整场通过，同时排除了这条控制的背景失败，以及会令该世界前车接触的隐藏几何。再看同一控制的另一速度世界，只要所有剩余布局中的前车都在车外，该格便可免跑。真实接口只要返回一个布尔位，无需告诉教师撞到了谁。遇到可能提前完成路线或共享背景条件不成立时，两种世界直接实问。"+link("results/world-bit-transport/protocol.md","单比特接口、适用条件与冻结成本")))+
             detail("视觉学生与几何真值教师",para("部署时的候选条件化评分器将预计通过概率乘名义行驶距离，选期望进度最高者。每个模型仅观察处在同一辆自车里的那段视频。另用同样的视觉输入训练有真值车距和尺寸的教师，在未见场景只能从图像预测几何，与在测试端直接读取真值的物理上限分开。"+link("src/motion_privileged_teacher.py","训练时真几何对照")+" · "+link("notes/motion-certificate-student.md","学生与等预算基线"))),
        "cohort_text":para("主要受控板由 HUGSIM 中 73 个不同重建构成，背景来自 KITTI-360、nuScenes、PandaSet 和 Waymo。匀速运动有 195 个当前状态，另有 73 个首末图像相同的加减速状态和 73 个晚近才变速的状态。后两组共用各自母本的当前位姿与未来，不能当作新增 146 条独立道路。视觉输入是原生三相机四时刻，速度干预在当前时刻保持三相机像素逐字节相同。"+
                        link("inputs/world-motion/acceptance.json","主板测量身份")+" · "+link("inputs/world-late-ramp/acceptance.json","晚近变速验收")+" · "+web("https://xdimlab.github.io/HUGSIM/","HUGSIM 作者项目"))+
             para(f'主物理终点是四秒内与指定前车无接触的行驶距离。发生接触记零。在同一候选菜单中除以最长名义距离得到 0–100 点。这一分数与 NAVSIM 官方 PDMS 各自独立。基础两动作中有 {dep["reversals"]}/195 个状态真正需要随交通速度切换操作，完美利用历史的平均机会为 {ci(dep["opportunity_m"])} 米。')+checks,
        "main_results":transport_summary(primary,wide,query)+student_summary()+model_history(),
        "external_results":base_external(),"prior_art":prior_section(),
        "decision_text":para("建议有条件立项。研究主问题是“少量黑盒执行反馈把同场景 VLA 决策约束到了哪一步”。最可辨认的贡献是把每个新候选的可证标签、不能判断的相反物理见证和整表所需真实费用一一对应。兼容约束集合、主动分裂和从仿真训练候选评价器都有直接前案。")+
              para("关键取舍在于标注接口。若前车精确几何可读，应先利用它，再向贵的背景评测部分询问。连背景点云也可读时，要与直接计算比较。原始 195 状态的 10,920 个前车标签以真几何在 CPU 上直接计算约 3.77 秒，宽范围教师仅构建几何格约需 12.56 秒。给受限接口的调用节省可以成立，泛化到开放几何的模拟器需要重新计算总成本。"+link("results/motion-label-transport/wide195/wall-clock.json","CPU 实测")+" · "+link("notes/background-bound.md","两种接口的调用下界"))+
              para("最值得投入的下一步是在另一套确实只暴露有限回执的多交通体评分器中，给出同一监督质量下的真实标注时间，并与相同顺序、仅复用同一控制的基线比较。对部署端，要求新 VLA 自己提出有风险差异的可执行备选，再比较同预算监督与保留原计划。现有自然试验已经说明，混合扰动上的学生改善不足以支撑原生驾驶普遍改善。"+link("notes/independent-review.md","独立审阅与可能改变判断的证据")),
        "replication":replication()}
    append_stage_content(ctx,final)
    native_receipt=TASK/"results/world-bit-confirm/acceptance.json"
    if native_receipt.exists():
        native=read(native_receipt)
        if native["status"]!="accepted":raise ValueError("Cannot publish an unresolved full-environment comparison")
        t=native["timed_aggregates"]
        direct,independent,shared=[t[k] for k in ("exhaustive","independent_fixed","shared_fixed")]
        ctx["highlights"][2]=(f'{direct["actual_calls"]} → {shared["actual_calls"]}',"独立八重建中实际发送的整场询问")
        ctx["headline_text"]+=para(f'同一组四次探测，在新跟车板按序开放局部反馈，平均 6.15 次即可复原五候选的 10 个标签。'
            f'另一组 8 个未用于选顺序的重建直接实测整场成败，逐项穷举、只在同一数值动作复用信息、进一步跨动作共享几何，实际分别问 {direct["actual_calls"]}、{independent["actual_calls"]}、{shared["actual_calls"]} 次。'
            f'三种策略在给定候选和路线门的标注阶段分别耗时 {direct["strategy_wall_s"]:.1f}、{independent["strategy_wall_s"]:.1f}、{shared["strategy_wall_s"]:.1f} 秒。'
            '在此接口的每个动作背景可能独立失败的假设下，这一板至少要问 40 次。如果还能取得前车真几何，一份事先固定的 40 问清单在封存结果上达到该下界。')
    subnav={"evidence":[("witnesses","物理见证"),("accounting","询问成本")],
            "transfer":[("online","原生完整仿真"),("binary","单比特在线验证"),("natural-risk","自然场景的风险"),
                        ("natural-actor","指定交通体")]}
    existing=ctx["main_results"]+ctx["external_results"]
    ctx["subnav"]={k:[(a,b) for a,b in rows if f'id="{a}"' in existing] for k,rows in subnav.items()}
    env=Environment(loader=FileSystemLoader(TASK/"src"),autoescape=select_autoescape(default=True),undefined=StrictUndefined)
    html=env.get_template("report.html.jinja").render(**ctx)
    PUB.mkdir(parents=True,exist_ok=True)
    (PUB/"index.html").write_text(html)
    print(PUB/"index.html",len(html),flush=True)


def replication():
    return (para("以下入口都位于本次独立项目。新代码、输入指纹、预注册、机器可读结果以及工作日志可以交叉核验。脚本运行环境与后端版本在对应任务记录中。")+
        table(["复核内容","材料"],[
          ["原始问题与改选经过",link("PLAN.md","计划与时间边界")+" · "+link("WORK_LOG.md","研究记录")],
          ["三视角受控数据",link("notes/world-views.md","原生渲染与Qwen")+" · "+link("inputs/world-motion/manifest.json","195个输入")+" · "+link("inputs/world-motion/equal-endpoints.json","首末相同群")],
          ["几何标签冻结与事后核对",link("results/motion-label-transport/blind-lock.json","盲预测哈希")+" · "+link("results/motion-label-transport/blind-predictions.npz","逐格三态矩阵")+" · "+link("results/motion-label-transport/verified-contacts.npz","独立真值矩阵")+" · "+link("results/motion-label-transport/query-traces.json","完整询问序列")],
          ["监督和学习实现",link("src/motion_label_transport.py","保守几何及查询")+" · "+link("src/motion_clearance.py","净空分布学习")+" · "+link("src/motion_certificate_student.py","等预算学生")+" · "+link("src/motion_query_controls.py","朴素阈值与最优决策对照")],
          ["独立外部评估",link("notes/navsim-motion-transfer.md","128自然日志协议")+" · "+link("notes/navsim-native-bank.md","不同完整行程的原生候选库")+" · "+link("results/world-motion-alpa15/acceptance.json","Alpamayo第二模型")],
          ["两台 DLC 与资源",link("monitor/README.md","公共监控与观察窗口")+" · "+link("monitor/cloud-config.json","实际节点配置")+" · "+link("monitor/queue-latest.json","公共脚本的当前观测")],
          ["独立验算",link("REPRODUCE.md","复核顺序、数据与命令")+" · "+link("results/delivery-audit/README.md","三态、询问与学生标签")+" · "+link("results/delivery-audit/target-accounting.json","目标与探测重复项")],
          ["独立学术审阅",link("notes/independent-review.md","先行工作、信息权限和研究风险")+" · "+link("results/independent-review/recomputed.json","直接原生／重定时与自然学生的独立核算")]],left=(0,1))+
        detail("复算顺序和单位",para("原始预测锁保留在原位。复核优先读取已有输入哈希、逐格预测、轨迹和实际结果。重新构建批次应给新输出根目录，避免把历史预测与后来改进的实现混用。核心验证顺序为输入与视角恒等、四个基础探测、盲态推导、锁定记录、独立物理真值、查询成本与学习对照。")+
          para("一个状态是一次重建中的决策时刻和具体前车起始条件。一笔世界／动作查询是为固定的一条控制和一个环境世界取得一个物理成败标签。实际行驶距离用米，受控局部得分用菜单内的点，官方评估用 NAVSIM PDMS。均值按状态等权，置信区间重采样原始重建或完整日志行程。同一状态中的动作、两种世界和同一行程里的样本不会被当作独立个体。"))+
        detail("最初被淘汰的研究方向",para("首轮检验共种子策略比较时，项目另外在128个真实NAVTEST场景生成并重评12,288条候选。用代理误差决定配对和采样的两种方案，在独立数据上没有稳定优于共用同一噪声的简单方案。新一轮的证书来自另行构造并运行的物理实验。"+
              link("notes/routing-pilot.md","首轮否证")+" · "+link("notes/hugsim-contrast.md","异域核查")+" · "+link("results/qwen-navtest-lockbox/coverage.json","新候选覆盖"))))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--final",action="store_true")
    build(ap.parse_args().final)
