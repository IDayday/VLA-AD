"""Compare genuinely executed whole-scene one-bit annotation trials and offline order baselines."""
from build_motion_report import TASK, detail, h, link, number, para, read, table
from feedback_data import save_json


def interval(result):
    lo,hi=result["ratio_reconstruction_bootstrap_p025_p975"]
    return f'{result["sparse_over_exhaustive"]:.4f} [{lo:.4f}, {hi:.4f}]'


def necessity(rows, field):
    return len({(r["id"],r["canonical_action"]) for r in rows if r[field] is False})


def run():
    src="results/world-bit-transport/"
    conf="results/world-bit-confirm/"
    bd=read(conf+"acceptance.json")
    if bd["status"]!="accepted":
        raise ValueError("Unresolved independent query disagreement")
    outcome=[]
    replay=[]
    lower=[]
    waived=[]
    for menu,title in (("qwen5","12 个重建，五条 Qwen 候选"),("mixed26","同 12 个重建，26 个混合候选")):
        receipt=read(src+menu+"/acceptance.json")
        assert receipt["status"]=="accepted" and not receipt["target_mismatches"]
        arms=receipt["actual_strategy_chart"]
        direct,method=arms["exhaustive"],arms["shared_safe_first"]
        outcome.append([title,receipt["canonical_target_count"],str(receipt["true_full_menu_failures"]),
                        f'{direct["total_calls"]} / {method["total_calls"]}',
                        f'{direct["strategy_wall_s"]:.2f} / {method["strategy_wall_s"]:.2f}',
                        interval(receipt["paired_reconstruction_intervals"]["strategy_wall_s"])])
        orders=receipt["frozen_offline_count_ablations"]
        replay.append([title,*[str(orders[k]["virtual_total_calls"]) for k in
                             ("independent_fixed","shared_fixed","independent_safe_first","shared_safe_first")]])
        native_rows=read(src+menu+"/label-parity.json")
        lower.append(necessity(native_rows,"exhaustive"))
        skipped=[r for r in native_rows if r["shared_label_source"]!="native_query"]
        assert all(r["exhaustive"] for r in skipped)
        waived.append(len(skipped))
    body=h("只读取整场成败的前瞻在线验证")+para(
        "从新的 12 个重建开始，另行锁定协议。每组直接穷举和稀疏策略都真正调用 HUGSIM、恢复相同初态。"
        "原生环境逐步执行固定的四秒数值控制，直到原生终止或耗尽四秒。独立教师进程只从评分端得到一个整场失败位，并且零前置探测，所有询问直接选自目标。"
        "每个数值动作有自己的未知背景失败，在两种前车速度间共用。该组实验的主动顺序优先选择较多几何布局预期能通过的目标。"
        "表中两数依次为穷举与该稀疏策略，时间包含查询、教师计算和进程通信。")
    body+=table(["菜单","目标数","真实失败","原生调用","标注阶段墙钟（秒）","耗时比 [95% 区间]"],outcome)
    body+=para(f'以上每组完整标签均与该组独立运行的穷举逐位相同。五候选和 26 候选两板分别免问 {waived[0]} 和 {waived[1]} 格，全部为真实失败。这个主动顺序实际问了每一个通过格，因此扩充菜单后墙钟只改善了几个百分点。用实测结果再离线比较四种事先固定的顺序，'
               "固定顺序逐个动作处理两个世界，单动作模型不跨不同动作约束车距。下表的计数只由封存数据回放得出。"+
               link(src+"qwen5/acceptance.json","五候选原生计时")+" · "+link(src+"mixed26/acceptance.json","26 候选原生计时"))
    body+=table(["菜单","单动作固定","跨动作固定","单动作优先查预测通过","跨动作优先查预测通过"],replay)
    body+=para("五候选初板上，固定顺序比主动顺序少查。我们在尚未使用的其余 8 个重建上前瞻锁定固定顺序，同时真实运行直接穷举、"
               "逐动作独立推理和跨动作共享几何三种策略。各策略先后位置按重建平衡。")
    rows=[]
    for k,title in (("exhaustive","直接穷举"),("independent_fixed","每动作单独几何，固定顺序"),
                    ("shared_fixed","跨动作共享几何，同一固定顺序")):
        a=bd["timed_aggregates"][k]
        rows.append([title,str(a["actual_calls"]),str(a["original_steps"]),number(a["oracle_wall_s"]),
                     number(a["teacher_wall_s"]),number(a["strategy_wall_s"]),number(a["with_scene_setup_s"])])
    body+=table(["独立 8 重建","原生调用","物理步","原生查询（秒）","教师与通信（秒）","标注阶段（秒）","各含场景初始化（秒）"],rows)
    contrast=bd["paired_contrasts"]
    body+=para(f'固定顺序共享教师对穷举的标注阶段耗时比为 {interval(contrast["shared_fixed_vs_exhaustive"]["strategy_wall_s"])}，'
               f'对相同固定顺序的逐动作教师为 {interval(contrast["shared_fixed_vs_independent_fixed"]["strategy_wall_s"])}。'
               f'三策略均恢复全部 {bd["full_menu_targets"]} 个目标，真实失败 {bd["true_full_menu_failures"]} 项。跨动作额外省下的五次查询分布在三个重建，另五个重建的固定查询序列相同。'
               '其中一个同序列重建的两次计时仍相差 3.80 秒。每个策略每个重建计时一次，整板观察到的 9.70 秒差还包含运行时间波动。'
               '这些计时从已给定数值候选、路线排除位和公共输入开始，并分别列有场景初始化开销。'
               '生成候选所用的 VLA 和前置路径重放不在单策略时钟内。按真实路点复测，重构整板路线门与传给教师的 Python 报文的中位成本分别约 16.5 毫秒、86.1 毫秒和 10.1 毫秒。'+
               link(conf+"acceptance.json","独立三策略验收")+" · "+link("results/world-bit-public-preparation/timing.json","分项计时边界"))
    rows=read(conf+"label-parity.json")
    lower.append(necessity([r for r in rows if r["strategy"]=="exhaustive"],"independent_native_bit"))
    body+=detail("全场景恢复的一个必要调用下界",para(
        "若某条控制至少在一个世界通过，却从未在这条控制上问到过一个通过位，就可以把它的未知背景失败设为真。"
        "所有已经问过的位仍然相同，但至少一个未问标签由通过变为失败。因此，任何在这个模型内保证恢复每一格的策略，每个这样的不同控制至少要问到一次通过。"
        f'三块板由逐条真值算出的必要调用下界分别为 {lower[0]}、{lower[1]}、{lower[2]}。这个必要条件针对动作背景确实可以独立变化的黑盒接口。'+link("notes/background-bound.md","前提与完整证明")))
    privileged=[]
    for name,title in (("qwen5","首批 Qwen 五候选"),("mixed26","首批混合 26 候选"),("confirm8","独立八重建五候选")):
        p=read("results/independent-review/"+name+"-geometry-replay.json")
        assert p["label_mismatches"]==0
        privileged.append([title,str(p["unique_slots"]),str(p["privileged_queries"]),str(p["label_mismatches"])])
    body+=detail("如果仿真供应方允许读取前车真几何",
        para("这个更强的接口能先算出两世界完整 17 帧的前车接触。如果该控制两边均被前车撞到，两格都是整场失败。"
             "否则从一边可通过前车的世界获取一个整场成败位，就知道了该控制的背景风险，另一格可随之填入。"
             "若背景每动作独立未知，该策略恰好达到给定前车几何时的逐实例查询下界。独立审阅在读取完整标签前构造了几何查询名单，再对封存的原生结果回放。")+
        table(["真实原生参考板","目标数","真几何＋未知背景回放所需查询","错标"],privileged)+
        para("这些查询数没有实际跑第三份 GPU 计时。HUGSIM 同时开放完整背景点云和路线时，还可以直接计算背景终点，这时上述黑盒下界也不适用。"+
             link("results/independent-review/geometry_plan.py","只读真几何的选问实现")+" · "+link("results/independent-review/mixed26-geometry-replay.json","独立再对原生标签核验")))
    body+=detail("初始时刻、同一空间姿态与静态背景",
        para("局部符号模型以四秒中的 17 个采样点为终点定义。完整原生环境在执行第 1 至 16 步时检测接触，起始帧不结算失败。"
             "前瞻 12 重建的真实起始前车均已分离，最小分离轴余量 10.70 米，独立 8 重建最小为 9.28 米。因而在这些实际参数下，两种时钟的真实前车标签相同。"
             "在未知几何模型里，是否包含零时刻会改变少数估计。严格去掉零时刻的 CPU 顺序回放中，共享主动顺序在两档分别需要 106 和 565 次询问，原来实测的为 107 和 566 次。独立八重建的逐动作固定顺序从 50 变为 49 次，跨动作固定顺序仍是 45 次，整张预测表逐位相同。"
             "对可能在恢复时刻已接触的外部环境，需要按实际检查时钟重新建立可行域。"+
             link("results/world-bit-clock-audit/mixed26.json","26 候选时钟核对")+" · "+link("results/world-bit-clock-audit/confirm_qwen5.json","独立八重建时钟核对")+" · "+link("results/independent-review/true-geometry-initial-clock.json","真实初始余量"))+
        para("HUGSIM 的背景失败取决于每拍车身内的点云计数是否超过阈值。一次通过不意味着所扫过的每个位置都没有背景点。另将完全相同的车体采样姿态绑定为同一未知背景事件。两板共 100 条五菜单动作各有私有姿态，任意动作背景组合都可由这些私有变量实现。"
             "在 312 条混合控制中有 6 条没有私有姿态，固定顺序与主动顺序的同姿态对照仍与原模型产生完全一样的调用序列。"+
             link("results/pose-background-baseline/audit.json","公开路径的姿态审计")+" · "+link("results/pose-background-baseline/replay-summary.json","同姿态背景的查询对照")))
    save_json(TASK/"results/report-binary.json",{"section":body,"background_lower_bounds":lower})


if __name__=="__main__":
    run()
