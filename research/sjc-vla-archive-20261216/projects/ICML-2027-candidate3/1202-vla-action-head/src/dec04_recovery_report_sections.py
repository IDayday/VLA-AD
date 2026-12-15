"""Render the current empirical reachability and deadline results in the formal research report."""
import os
from html import escape
from residual_panel import ROOT, read


def sections(folder, report, table, link):
    text=""
    reach=folder/"reachable-starts"
    if (reach/"results.json").is_file():
        d=read(reach/"results.json");rows=[]
        for k,label in (("VLA-TUNE-confirmation-01","确认集，空间 VLA β=.01"),("VLA-TUNE-confirmation-04","确认集，空间 VLA β=.04"),
                        ("VLA-TEST-01","NAVTEST，空间 VLA β=.01"),("VLA-TEST-04","NAVTEST，空间 VLA β=.04"),
                        ("World4Scorer","NAVTEST，World4Scorer")):
            s=d["groups"][k]["by_condition"];a=s["depth3-inclusive-all"];b=s["depth3-earlier-all"]
            rows.append([label,f'{a["different_physical"]:,} / {a["windows"]:,}',f'{b["different_physical"]:,} / {b["windows"]:,}',
                         f'{a["max_distance_median_p95_max"][0]:.2f} 米'])
        text+=('<h3>四帧传感器输入完全相同，规划器真的会发出两条不同轨迹吗？</h3>'
               '<p>让同一模型在一段实有录制的两个不同时刻启动。两次都从各自起点的视觉基础动作出发，随后连续使用自己刚发出的命令。'
               '两次运行最后三条边全部连续，最后四帧相同。只要两条发令不同，单凭这份输入就无法同时还原两种合法启动历史。表中记的是存在一对分歧的窗口数；每个窗口只选一次。</p>')
        text+=table(["模型与评测集","允许在窗口首帧或更早启动","两次都在四帧之前启动","分歧窗口内最大位置距离的中位数"],rows)
        cross=reach/"same-population.json"
        if cross.exists():
            v=read(cross)["groups"]
            names=(("VLA-01","VLA β=.01"),("VLA-04","VLA β=.04"),("World4Scorer-all","World4Scorer"))
            text+='<details><summary>把可证明唯一和已找到反例的情况放在同一分母上</summary><p>三行都是 NAVTEST 的同一批 6,876 个四帧连续窗口。第三类在这段录制的所有合法起点上恰好发出同一轨迹，但仅凭所用当下充分判据无法保证。两项证明与反例的交集为空。</p>'
            text+=table(["同一窗口集合","当前请求可证明唯一","找到两个合法起点给出不同发令","两项检验均未命中"],
                        [[label,*[f'{v[key][field]:,}' for field in ("request_local_sufficient","two_attainable_different","neither_of_these_tests")]] for key,label in names])
            text+=link(cross,"逐窗口交集合并及两种证明前提")+'</details>'
        composition=reach/"gap-by-history.json"
        if composition.is_file():
            d=read(composition)["panels"]["TEST"]["outcomes"]["missing_decision"]
            groups=d["strata"]
            text+=(f'<p>将相同 β=.01 条件下“实际前一发令减精确前一基础动作”的 {d["whole_population_points"]:.3f} ePDMS 点分差逐行配对，'
                   f'{groups["eligible_agree"]["points_contributed_to_all"]:.3f} 点来自这段录制中所有合法起点均产生同一终点的窗口，'
                   f'{groups["eligible_ambiguous"]["points_contributed_to_all"]:.3f} 点来自确有两条不同可达轨迹的窗口，'
                   f'其余 {groups["short_history"]["points_contributed_to_all"]:.3f} 点来自不足四帧连续历史的请求。'
                   '读者因此可以区分选定重建器的分数损失与可辨识性反例的覆盖。'+link(composition,"按同一指标和分母逐项加总")+'。</p>')
        raw=reach/"real-requests/PASS.json"
        if raw.is_file():
            r=read(raw)
            text+=f'<p>六个按中位距离选出的样本均经过实际独立启动验证。{r["actual_paths"]} 条路径共 {r["requests"]} 次真实 API 调用逐条与冻结发令一致。'+link(raw,"逐步动作、四帧共同后缀与实际位置差")+' · '+link(reach/"results.json","全部合法启动时间的枚举")+'。</p>'
            plot=ROOT/"results/figures/reachable-start-plans.png"
            if plot.exists():text+=(f'<figure><img src="{escape(os.path.relpath(plot,report.parent),quote=True)}" alt="空间 VLA 在相同末四帧、两种真实启动时间下发出的不同四秒轨迹" style="width:100%;max-width:950px;height:auto">'
                                    '<figcaption>NAVTEST 上 β=.04 的中位案例。提前 8 秒与提前 3 秒启动，两次均在四帧出现前就开始运行，所发轨迹相差 3.44 米。'
                                    +link(ROOT/"results/figures/reachable-start-plans.pdf","矢量图")+'</figcaption></figure>')
    slow=folder/"interrupted-memory/deadline-dsw/PASS.json";fast=folder/"single-pass-recovery/deadline-dsw/PASS.json"
    if slow.is_file() and fast.is_file():
        a,b=[read(p)["by_cohort"]["uniform"] for p in (slow,fast)]
        text+=('<h3>半秒内能返回什么命令</h3><p>开发集均匀抽取的 24 条已解码请求各测两次，基础和四帧重建在同一次调用中依次生成。'
               f'基础动作的中位就绪时间 {a["median_p95_ms"]["base"][0]:.0f} 毫秒，四帧重建为 {a["median_p95_ms"]["reconstruction"][0]:.0f} 毫秒。'
               f'500 毫秒时 {a["deadlines"]["500"]["counts"].get("base",0)}/48 次只有基础动作可发。'
               f'只编码一次当前图像的学生在另一遍相同请求上耗时中位数 {b["median_p95_ms"][0]:.0f} 毫秒，{b["by_deadline"]["500"]["student_ready"]}/48 次按时返回，'
               f'其中 {b["by_deadline"]["500"]["different_action_ready"]} 次选择不同于基础策略。'
               +link(slow,"四帧逐请求就绪时刻")+' · '+link(fast,"单次编码的真实发令与就绪时间")+'。</p>')
        rows=[]
        for panel,label in (("TUNE-dev","开发集"),("TUNE-confirmation","独立确认集")):
            p=folder/"single-pass-recovery"/panel/"opened.json"
            if p.exists():
                d=read(p);v=d["student_contrasts"]["b01-p20"];x=v["base"]
                rows.append([link(p,label),f'{d["native_rows"]:,}',f'{100*x["IL"]:.3f}',f'{100*x["arm"]:.3f}',
                    f'{100*v["frames"]["IL"]:.3f}',f'{100*x["difference"]:+.3f} [{100*x["ci95"][0]:.3f}, {100*x["ci95"][1]:.3f}]'])
        if rows:text+='<p>将冻结学生仅用于真正中断的请求。下表在固定日志上对所有中断模式精确求期望，条件为 β=.01、20% 独立丢失，每次完成的选择均会下发。</p>'+table(
                ["原生切分","请求数","基础回退","单次编码回退","四帧回退","单次编码减基础，95% 录制区间"],rows)
        plot=ROOT/"results/figures/recovery-score-and-deadline.png"
        if plot.is_file():
            text+=(f'<figure><img src="{escape(os.path.relpath(plot,report.parent),quote=True)}" alt="四帧恢复在不同掉线率的原生分数增量，以及相同开发请求上三种动作的实际就绪时刻" style="width:100%;max-width:1000px;height:auto">'
                   '<figcaption>左图的阴影为按源录制配对的 95% 区间。右图每种操作各有 48 次实测，来自随机序列固定的 24 条开发请求，每条两次；短实线为中位时间。'
                   +link(ROOT/"results/figures/recovery-score-and-deadline.pdf","矢量图")+'</figcaption></figure>')
    pilot=folder/"recovery-issued-deadline/PASS.json"
    if pilot.is_file():
        d=read(pilot);s=d["scores_points"]
        text+=(f'<p>另取四段连续开发片段、各八步，实际发令线程在 500 毫秒预算内选择最新可用动作；下次决策与原生评分均使用已发出的命令。'
               f'同一组 {d["unique_loss_edges"]} 次人工中断下，32 个请求的原生 ePDMS 分别为基础回退 {s["base"]:.3f}、四帧回退 {s["frames"]:.3f}、'
               f'单次编码 {s["student"]:.3f}。按时可用性和小样本分数受测量硬件、输入顺序和分支选择影响。'
               +link(pilot,"实际发令、时限与原生逐帧评分")+'。</p>')
    estimator=folder/"four-slot-online-estimator"
    choice=estimator/"formal/EXTENSION-DECISION.json"
    if choice.is_file():
        decision=read(choice);hold=read(estimator/"formal/opened.json")["by_role"]["hold"]
        br=decision["hold_brier_reduction"];agree=decision["paired_actual_teacher_current_decision_agreement"]
        if decision["status"]!="PASS" or br["rows"]!=hold["rows"]:raise ValueError("Incomplete paired estimator evaluation")
        text+=('<details><summary>用全部四个时刻直接学习实际发令，能否进一步改善估计</summary>'
               '<p>另用冻结视觉塔的逐图特征和合法自车信息，训练参数量相同的当前时刻与四时刻读出。两臂使用相同候选、训练边、三个种子、优化预算及互斥源录制。'
               f'只在训练域留出的 {hold["rows"]:,} 个请求、{hold["recordings"]} 个录制上评价。Brier 分数越低越好，'
               f'当前时刻 {hold["by_arm"]["current"]["brier"]:.6f}，四时刻 {hold["by_arm"]["four"]["brier"]:.6f}。'
               f'四时刻带来的降幅为 {br["mean"]:+.6f} [{br["ci95"][0]:+.6f}, {br["ci95"][1]:+.6f}]。</p>')
        delta=agree["teacher_differs_from_base"];n=hold["rows"];subset=delta["rows"]
        vals=hold["by_arm"]
        text+=(f'<p>在目标发令不同于基础动作的 {subset} 条请求中，两臂从 {round(subset*vals["current"]["agreement_when_online_differs_from_base"])} 条改善至 '
               f'{round(subset*vals["four"]["agreement_when_online_differs_from_base"])} 条。看全部 {n:,} 条，实际命令一致数为 '
               f'{round(n*vals["current"]["online_agreement"]):,}、{round(n*vals["four"]["online_agreement"]):,}；直接采用基础动作则有 '
               f'{round(n*vals["current"]["base_agreement"]):,} 条相同。')
        if not decision["supports_follow_on"]:text+='按预先登记的条件，本项止于训练域的实际动作检验。'
        text+=link(choice,"完整差值、源录制区间及扩展判据")+' · '+link(estimator/"README.md","可用历史与真实图像核验")+'。</p></details>'
    return text
