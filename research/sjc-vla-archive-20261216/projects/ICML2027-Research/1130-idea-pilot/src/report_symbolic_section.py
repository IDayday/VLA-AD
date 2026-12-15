"""Format the solver's independently verified certificates and counterexamples for the report."""
from collections import Counter
from build_motion_report import TASK,detail,fig,h,link,para,read,table
from feedback_data import save_json


def run():
    d=read("results/motion-symbolic/summary.json")
    body=h("无法判断时，给出两套相反的物理见证")
    body+=para("粗几何格有两个不同的拒答原因。某些边界只是分箱太粗。另一些确实有两种物理布局，能复现同样的四个探测结果，却让新轨迹产生相反后果。对每项未定候选分别搜索一个通过见证和一个接触见证。排除其中一类后才能贴标签。两类都找到时，把具体数值交给独立碰撞器重放。")
    rows=[]
    for name,title in (("blind54/VLA","新车距与时刻"),("crossing/VLA","交叉车道"),("pooled/VLA","合并 Qwen 候选")):
        r=d["stats"][name]
        rows.append([title,str(r["targets"]),str(r["coarse"]),str(r["fine_certified"]),str(r["certified"]),
                     str(r["opposed_witnesses"]),str(r["false_safe"]+r["false_hit"])])
    body+=table(["候选族","世界／动作","粗格确定","细格确定","符号求解后确定","双见证","错标"],rows,bold=(2,))
    raw,retimed=Counter(),Counter()
    for path in sorted((TASK/"results/motion-symbolic/full").glob("*.json")):
        for cell in read(path)["cells"]:
            if 2<=cell["a"]<=6:
                out=raw if cell["a"] in (2,5) else retimed
                out.update(targets=1,certified=int(cell["pred"]!=0),hit=int(cell["pred"]==1))
    body+=para(f'只看直接从动作头采样、没有改过行驶节奏的 IL 和 RL 轨迹，覆盖为 {raw["certified"]}/{raw["targets"]}，其中 {raw["hit"]} 个被证实接触。三种重定时候选的覆盖为 {retimed["certified"]}/{retimed["targets"]}，其中 {retimed["hit"]} 个被证实接触。较慢的衍生轨迹在这批数据中更容易判断。')
    body+=para("按实际后果看，125 个接触中有 52 个能提前确定（41.6%），565 个通过中有 415 个能提前确定（73.5%）。以接触标签作训练正例时，需要保留各自的分母。"+
               link("results/independent-review/recomputed.json","按原生、重定时与接触分项核对"))
    body+=para('在 165 对反例中，两侧甚至可以共用同一 4.5×1.8 米普通车身，仅改变初始车距就足以翻转结果。下面给出可以逐帧检查的一对。'+link("results/motion-symbolic/summary.json","符号推导与两套求解器独立核查")+" · "+link("results/motion-symbolic/passenger-counts.json","固定常规车身的敏感性"))
    body+=fig("opposite-witnesses.png","普通车身完全相同，改变初始车距，四个探测标签相同而同一条IL减速计划的物理后果相反。","PandaSet scene-039。两种解释都使慢车世界的继续动作接触、让行动作通过，快车世界两项均通过。固定同一条新的 Qwen IL 减速计划，24.59 米初距下全窗最小余量 1.22 米。18.50 米时首次采样接触在 2.75 秒。下方矩形采用同一时刻、同一空间比例。"+link("results/motion-symbolic/example-passenger.json","数值和全部角点"))
    body+=para("这里的不可辨识以四个成败反馈、给定车道、干预速度和自车轨迹为条件。两种解释中的当前相机图像可以不同。额外标定、距离测量或一项区分它们的新探测，都有可能消除歧义。")
    body+=detail("公式、数值边界与询问顺序",para("设 θ 表示未知车距、长和宽，D 是已观察到的探测反馈，V(D) 是能复现 D 的全部 θ。新候选在 V(D) 中的接触世界集合与通过世界集合如果都非空，则仅凭现有反馈，任何确定答复都会在其中一种物理解释下出错。若 V(D) 本身为空，需核查模型并询问真实评分器。")+
        para("在指定的 17 个采样时刻，两个有向矩形在四个分离轴上都重叠即接触。车辆沿给定车道运动时，各投影约束关于未知量是线性的。一条轨迹发生接触对应至少一个采样时刻满足该约束。数值舍入采用向外的保守界，明确区分可满足、不可满足和边界。预注册全菜单中，3,588 格有 2,858 格可确定、707 格有相反见证、23 格属于数值边界。事后加入“同一世界同一时刻同一数值姿态共用同一接触事件”的恒等约束，23 格均得到第二个求解器和真值支持，原生五候选主结果保持。")+
        para("从两个物理见证启发下一次询问也做了公平对照。按候选标签模式分裂的策略在整板少确定了一些额外标签。按几何分裂的简单策略已经很强。求解器的实证贡献集中在可判与不可判的分界。"+
             link("notes/motion-symbolic.md","求解协议")+" · "+link("results/motion-symbolic/shared-acceptance.json","事后边界复核")+" · "+link("results/motion-symbolic/active-outcomes.json","询问策略比较")))
    decisions=read("results/motion-decision-identification/summary.json")["totals"]
    s=decisions["pooled"]
    body+=detail("成败不确定，能否仍然判断两个动作的优先次序？",
                 para("对同一世界的五个候选枚举全部可能的成败组合。基线逐项使用完全相同的单候选结论，并让各自尚有歧义的候选自由组合。联合求解要求同一套隐藏几何可以同时解释五项结果。双方均以无接触时的行驶距离作为回报，并允许同撞时打平。")+
                 para(f'共 {s["pair_count"]:,} 对候选。逐项方法能确定 {s["independent_weak"]} 对不会出现相反排序，联合方法能确定 {s["joint_weak"]} 对。新确定的 {s["added_weak"]} 对在逐项判断时两边的成败都不确定，其中 {decisions["crossing"]["added_weak"]} 对来自路口。新增关系均允许打平。能保证存在一个始终最优动作的世界从 {s["certain_winner_independent"]}/{s["worlds"]} 增至 {s["certain_winner_joint"]}/{s["worlds"]}。两求解器共同排除了 {s["pattern_excluded"]} 个联合组合，另外 {s["pattern_retained_numeric_boundary"]} 个数值边界保守保留。实际成败在全部保留集合中。这项次级分析复用同一批道路。'+
                      link("notes/decision-identification.md","判断标准")+" · "+link("results/motion-decision-identification/summary.json","逐世界的额外偏好与最佳候选")))
    save_json(TASK/"results/report-symbolic.json",{"complete":True,"section":body})


if __name__=="__main__":run()
