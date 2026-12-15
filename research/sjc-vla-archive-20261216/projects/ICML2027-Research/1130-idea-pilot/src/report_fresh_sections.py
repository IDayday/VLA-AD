"""Build the small independent panels and natural-driving sections in the formal report."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
from build_motion_report import TASK,ci,detail,fig,h,link,mean,number,para,read,table
from feedback_data import save_json


def transport(cohort,pop):
    d=read("results/motion-label-transport/"+cohort+"/summary.json")["populations"][pop]
    return d["families"],d["real_scoring_costs"]


def new_boards():
    panels=[
        ("原跟车板，宽范围","wide195","all195",195,73),
        ("新车距、新决策时刻","blind54","all54",54,28),
        ("原生交叉车道","crossing","all_crossings",15,5)]
    rows=[]
    for title,folder,pop,n,g in panels:
        families,cost=transport(folder,pop)
        a,b=[families[k]["geometry_only"] for k in ("native_vla","all_targets")]
        v=cost["native_vla"]["by_budget"]["4"]["maximum_split"]["including_four_probe_calls_per_case"]
        m=cost["all_targets"]["by_budget"]["4"]["maximum_split"]["including_four_probe_calls_per_case"]
        rows.append([title,f"{n} / {g}",f'{a["certified"]:,}/{a["targets"]:,}',f'{b["certified"]:,}/{b["targets"]:,}',
                     str(b["dangerous_false_safe"]+b["false_contact"]),ci(v),number(mean(m))])
    body=h("更换车距、观察时刻和来车方向")+para("54 个新状态从 28 个未参加视觉学生拟合的旧板留出重建中抽取，决策时刻均改变。前车中心距在 10.60–33.66 米之间，抽样时与自车速度独立，入组后的相关系数为 0.018。接口分别冻结自车候选、四个源探测、教师的盲预测及学生的动作，然后打开新目标真值。横向压力板来自 5 个原生 HUGSIM 场景的既有车道方向，每处 3 个输入相位。各方向从原场景的车流模板延伸，完整运动窗口超出原始车流记录支持。")+\
        table(["验证板","状态 / 重建","VLA 可证 / 目标","全部可证 / 目标","错标","VLA 完整调用（次）","混合完整调用（次）"],rows)
    cf=read("results/motion-label-transport/crossing/summary.json")["threshold_and_phase"]["all"]
    q=cf["original_longitudinal_threshold"]
    body+=para(f'横向来车时，距离交点更近的车辆可能已经驶过。更远的车辆反而与自车同时进入冲突区。在 780 个世界／候选格中，保持其他条件、改变初始相位，可以在 298 格观察到“更小相位通过、更大相位接触”。沿用原纵向阈值会把 {q["dangerous_false_safe"]} 次接触判成通过。把自车轨迹变换到原生交叉车道坐标后，二维检查恢复了上表结果。'+link("results/motion-label-transport/crossing/nonmonotone-diagnostic.json","相位反例")+" · "+link("results/motion-label-transport/crossing/acceptance.json","路口盲测")+" · "+link("results/motion-label-transport/blind54/acceptance.json","新车距盲测"))
    d=read("results/motion-shift-deployment/summary.json")["menus"]["il3"]
    body+=para(f'54 个新观察中，IL 原生三选一的视觉学生在四次探测、完整恢复、等预算随机标注下，分别得到 {mean(d["all_four"]["score"]):.2f}、{mean(d["all_complete"]["score"]):.2f}、{mean(d["all_random_mean"]["score"]):.2f} 点。完整恢复相对等预算随机为 {ci(d["all_complete"]["minus_all_random_mean_pp"],2,True)} 点。训练时使用真实车距和尺寸、部署仍只看同一传感器的教师为 {mean(d["geometry_supervised"]["score"]):.2f} 点。'+link("results/motion-shift-deployment/summary.json","54 状态的全部学生与对照"))
    rows=[]
    for label,f in (("原跟车","primary"),("新车距","blind54"),("横向来车","crossing")):
        x=read("results/motion-minimum-queries/"+f+".json")["metrics"]
        d=read("results/motion-query-controls/"+("" if f=="primary" else f+"/")+"all-summary.json")["vla"]["metrics"]
        rows.append([label,number(mean(x["hindsight_complete_after_four"])),number(mean(x["adaptive_complete_after_four"])),
                     number(mean(d["independent_bestfirst_cold_decision_calls"])),number(mean(d["space_split_cold_decision_calls"]))])
    body+=detail("完整监督与只确定赢家的不同成本",table(["场景","事后最少，含四次探测","真实标签顺序回放","只选赢家，逐世界优先问长轨迹","只选赢家，共享几何分裂"],rows)+para(
        "事后最少是对每个原生五候选板的所有补问子集逐一计算，使用了已知答案，是该保守教师的理想下界。右两列从零开始，以达到同一最大局部进度作为结束条件。横向板上直接优先询问名义路程长的动作更便宜。"+link("results/motion-minimum-queries/crossing.json","子集穷举与下界")+" · "+link("results/motion-query-controls/crossing/all-summary.json","路口强基线")))
    return body


def other_vla():
    d=read("results/motion-label-transport/alpa20/summary.json")
    rows=[]
    for name,title in (("alpa3","Alpamayo 单独三条原生计划"),("qwen5","Qwen 两头共五条候选"),("combined8","两模型合计八条")):
        x=d[name];rows.append([title,f'{x["covered"]}/{x["targets"]}',str(x["wrong"]),ci(x["additional_queries"]),
                              ci(x["standalone_queries"]),number(mean(x["exhaustive_unique"]))])
    return detail("另一个 VLA 家族能复用同一组探测吗？",para("20 个不同重建由输入哈希选定，使用原生 Alpamayo 1.5 单独生成慢世界、快世界和重复当前图的三条轨迹，实际跨世界执行。四次初始探测可跨两个模型复用。此项行动族复核是在已经看过该模型原生驾驶表现后增加。")+
        table(["真实候选","四探测已认证","错标","探测已付时额外询问","含四次初始探测","该组单独穷举"],rows)+
        para("3 条候选只有 6 个世界／动作组合，独立使用时的省额很小。跨模型累积更多候选后，同一批探测的成本才有较明显的摊薄。两模型读取的历史窗口和生成噪声不同。"+link("results/motion-label-transport/alpa20/summary.json","跨家族证书")+" · "+link("results/world-motion-alpa15/acceptance.json","原生推理与重复输入验收")))


def dynamics():
    d=read("results/motion-dynamic-cert/initial-summary.json")
    rows=[]
    for name,title in (("A_constant","假定后续速度恒定"),("B_shared_a","共用未知加速度和几何"),("C_shared_geometry","仅共用几何，各世界可单独变速"),("D_separate_worlds","两世界各用本侧探测")):
        # The stored labels are descriptive. Use their registered alphabet for lookup.
        rr=[]
        for regime in ("shared","independent"):
            m=d[regime]["scopes"]["native"]
            r=m[next(k for k in m if k.startswith(name[:1]+"_"))]
            rr.extend((f'{r["certified"]}/{r["total"]}',f'{r["dangerous_false_safe"]} / {r["false_contact"]}'))
        rows.append([title,*rr])
    body=(h("哪些因素可以在两个反事实世界间共用")+para("在同一 54 个当前状态和已冻结的 VLA 路径上更换未来。前车决策后的恒加速度从 −1.5 到 +1.5 m/s² 抽取，减速到零以后保持停止。一组快慢世界共用同一未知加速度，另一组的两侧独立抽取。在这个受控检验中，教师只见四个反馈和已指定的初速度。")+
        table(["教师使用的假设","真实共用加速度，可证","漏判接触 / 误报","真实独立加速度，可证","漏判接触 / 误报"],rows))
    body+=para("模型可以更保守地允许两世界各自加速。这样减少可直接出具的标签。若真实运动会响应干预，盲目沿用恒速假设就可能得到错误的通过结论。使用共同几何、独立动力学的宽模型出证，仅用较紧的模型选择下一次询问，在另一组新随机加速度中保持了正确标签，但没有减少完整恢复的询问次数。"+
               link("results/motion-dynamic-cert/README.md","动力学模型与成败")+ " · "+link("results/motion-dynamic-cert/v2/README.md","第二批加速度的询问顺序确认"))
    return body


def tune():
    j=read("results/navsim-native-bank/summary.json")["populations"]["full"];metrics=j["methods"]
    rows=[]
    for k,n in (("first_seed","原生第一条样本"),("medoid","几何共识候选"),("ego_short_kinematic","短时自车运动基线"),("four_front","只从四次探测学习"),("complete_front","恢复完整训练表的视觉学生"),("oracle","用最终 PDMS 事后选择")):
        r=metrics[k];rows.append([n,number(mean(r["pdms"]),4),ci(r["minus_medoid_pp"],4,True)])
    comp=j["direct_comparisons"];official=read("results/motion-official-transfer/summary.json")["central"]
    return (h("在 32 个完整行程的 160 个场景中排序原生候选")+para("这次用官方 TUNE 的 32 个完整真实行程，全部与上一组 NAVTEST 行程不重叠。每个场景在一次真实四帧输入下生成 16 个不同种子的原生 Qwen RL 候选，共 2,560 条，分别用官方评分器评估。几何共识选择与其他候选平均距离最小的轨迹。学习方法在预设的 52 个中央前车场景替换该选择，其他场景使用相同共识默认。")+
        table(["选择策略","平均官方 PDMS","相对几何共识（点）"],rows,bold=(4,))+
        para(f'完整监督学生相对只从四探测学习为 {ci(comp["complete_front_minus_four_front_pp"],4,True)} 点，相对同成本随机监督为 {ci(comp["complete_front_minus_random_mean_front_pp"],4,True)} 点。16 个候选在每一个场景中的官方责任碰撞和 TTC 分项均相同，候选间微小的主要分差来自进度。这批自然日志支持检验排序接口和精确成本归因，无法识别谁更能避免真实碰撞。'+link("results/navsim-native-bank/summary.json","160 场景全部排序器")+" · "+link("results/navsim-native-bank/official-components.npz","2,560 条官方分项"))+
        detail("局部前车假设直接外推到官方责任碰撞",para(f'在预先限定的 52 个场景，每场先问 4 个按候选路程分位数选择的官方责任碰撞标签，剩余 12 项封存。正式指标的 {official["targets"]} 个余下结果中，有 {official["actual_penalized"]} 个受罚。允许未知前车速度、车距和尺寸后，证书给出的标签数为 {official["covered"]}。真实的多车责任归因与局部指定前车接触是不同的数据生成过程。'+link("notes/official-label-transfer.md","独立冻结协议")+" · "+link("results/motion-official-transfer/summary.json","真实分项外推结果"))))


def high_fidelity():
    heading=h("完整环境中的验证")
    if not (TASK/"results/world-gap-native-validation/acceptance.json").exists():return heading
    return heading+para("在新车距板中按输入哈希选 8 个不同重建。每个重建都实际执行 7 条固定控制，分别进入慢世界、快世界和无新增前车的共同背景，共 168 个原生回合、2,587 个物理步。112 个有前车回合的终止与前车、背景或路线的最早失败事件逐项相符。95 个与指定前车无接触的格中，有 2 个因背景碰撞失败。66 个被教师认证与前车无接触的格中有 1 个仍发生背景碰撞。"+link("results/world-gap-native-validation/summary.md","168 个真实环境回合"))+\
        para("另在 4 个输入固定的重建上，按哈希给定的加速度轨迹在每个 4 Hz 步向原生前车规划器注入相应平均速度，实际运行 32 回合和 472 步。原生前景事件与独立几何判断逐步一致。"+link("results/world-dynamic-native-validation/summary.md","加速度注入与原生标签"))

def native_online():
    d=read("results/world-native-query/acceptance.json")
    if d["status"]!="accepted":
        raise ValueError("Incomplete full-environment trial")
    rows=[]
    for key,title in (("exhaustive","直接查询每个原生目标"),("sparse","先做四个标准探测")):
        arm=d["strategy_totals"][key]
        rows.append([title,str(arm["probe_calls"]),str(arm["total_calls"]-arm["probe_calls"]),str(arm["total_calls"]),
                     f'{arm["native_steps"]:,}',number(arm["strategy_wall_s"]),str(arm["target_mismatches"])])
    interval=d["paired_reconstruction_intervals"]["strategy_wall_s"]
    lo,hi=interval["ratio_reconstruction_bootstrap_p025_p975"]
    return (h("完整环境在线实测，四探测的固定成本")+
            para("在 8 个不同重建对两种标注策略分别实际计时。每次只执行一条冻结控制与一个速度世界，重新初始化并渲染传感器，直到原生环境终止或满四秒。目标包含前景、背景及偏离路线产生的原生失败。两策略各自发起真正的仿真，交错执行，最后才与独立回执比较。")+
            table(["策略","初始探测","目标调用","合计","物理步","策略耗时（秒）","错标"],rows)+
            para(f'两者均恢复了全部 80 个目标，其中 12 个为原生失败。先做标准探测省了 27 次目标查询，同时多付 32 次探测，合计多问 5 次。稀疏与直接实测的耗时比为 {interval["sparse_over_exhaustive"]:.3f}，按重建重抽样的 95% 区间为 [{lo:.3f}, {hi:.3f}]。这一轮能读取原生事件类型。每个动作的背景影响只有得到同一控制的实际结果才能沿用。'+
              link("results/world-native-query/summary.md","端到端计时与范围")+" · "+link("results/world-native-query/acceptance.json","原生调用和完整性验收")))


def run():
    files={"symbolic":"results/report-symbolic.json","binary":"results/report-binary.json",
           "risk":"results/report-natural-risk.json","actor":"results/report-natural-actor.json",
           "forks":"results/report-forks.json","new64":"results/report-observed-prior.json"}
    sections={k:read(p)["section"] for k,p in files.items() if (TASK/p).is_file()}
    body=new_boards()+high_fidelity()+native_online()+sections.get("binary","")+dynamics()
    supplement=other_vla()
    cur=read("monitor/queue-latest.json")
    date=cur["updated_utc"].replace("T"," ").split(".")[0]
    jobs="、".join(q["job_id"]+"（"+q["status"]+"）" for q in cur["jobs"])
    supplement+=detail("实验运行位置和资源",para("原生渲染、Qwen 与 Alpamayo 推理，以及短回合验证在 DSW 的一张卡上分时执行。标签推理、查询回放、统计和学习器均可在 CPU 运行。新增检测权重从 torchvision 官方发布端通过指定线路下载，共 189,291,012 字节。复用了已有的 Qwen、Alpamayo、DINO 和模拟器资产。公共排队脚本的最近一次记录为 "+date+" UTC，"+jobs+"。"+
            link("monitor/queue-latest.json","公共监控最近记录")+" · "+link("monitor/cloud-config.json","实际节点配置")))
    external=sections.get("risk","")+sections.get("actor","")+sections.get("new64","")
    save_json(TASK/"results/report-sections.json",{"complete":set(files)==set(sections),"fresh":body,"tune":tune(),"natural":external,"additional":supplement,
               "symbolic":sections.get("symbolic",""),"forks":sections.get("forks",""),
               "asof_utc":datetime.now(timezone.utc).isoformat()})


if __name__=="__main__":run()
