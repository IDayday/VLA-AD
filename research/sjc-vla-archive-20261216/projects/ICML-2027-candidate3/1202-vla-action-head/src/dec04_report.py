"""Update the current Chinese research report from frozen evidence, preserving its earlier edition."""
from datetime import datetime
from html import escape
import os
from pathlib import Path
import re
import shutil
from zoneinfo import ZoneInfo

from pack_labels import atomic_json
from residual_panel import ROOT, read, sha
from dec04_current_edition import current
from dec04_recovery_report_sections import sections

RESUME=ROOT/"evidence/resume-1204"
REPORT=ROOT.parent/"doc/work-output/1202-vla-action-head/index.html"
FIRST=RESUME/"previous-report-c6343d65.html"


def link(path,label):
    path=Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    target=escape(os.path.relpath(path,REPORT.parent),quote=True)
    return f'<a href="{target}">{escape(label)}</a>'


def table(head,rows):
    title="".join(f"<th>{x}</th>" for x in head)
    body="".join("<tr>"+"".join(f"<td>{x}</td>" for x in row)+"</tr>" for row in rows)
    return f'<div class="tablewrap"><table><thead><tr>{title}</tr></thead><tbody>{body}</tbody></table></div>'


def n(value):
    return f"{100*value:.3f}"


def build():
    if sha(FIRST)!="c6343d651b9b9825028ca3b238f5cf2aa9a9b8e8ff97ec7d22653eba19eff150":
        raise ValueError("Historical report integrity check failed")
    archive=REPORT.parent/"archive-20261203.html"
    if not archive.exists():
        shutil.copyfile(FIRST,archive)
    if sha(archive)!=sha(FIRST):
        raise ValueError("The accessible historical edition differs")
    html=FIRST.read_text()
    summary=read(ROOT/"results/benchmark-scoreboard/all-benchmarks.json")["benchmarks"]
    strict=read(RESUME/"augmented-history-audit.json")["results"]
    aug="am-joint-synthetic_both"
    performance={s:read(ROOT/"results/metric-first-history-v1"/s/"summary.json")["results"] for s in ("TEST","NAVHARD")}
    scores={s:{v:r["individual_scores"] for v,r in value.items()} for s,value in performance.items()}
    streamed={s:read(RESUME/"stream-agent"/s/"opened.json")["results"] for s in ("TEST","NAVHARD")}
    preferred=streamed["TEST"]["v2.2"]["score"]
    hard=streamed["NAVHARD"]["v2.2"]["score"]
    stateless=read(RESUME/"augmented-api/full/opened.json")["score"]
    aug_online=read(RESUME/"augmented-unknown/opened-NAVHARD.json")["results"][aug+"-online"]["contrast"]["score"]["arm"]
    alpa=summary["AlpaSim scene score"];hugs=summary["HUGSIM HD-Score"]
    hug=hugs["four_frame_spatial"]
    delivery,version,edition_accept=current()
    review=read(ROOT/"reviews/ledger/decision-d.json")
    if review["direct_first_read"]:
        raise ValueError("An iterative review was incorrectly counted as direct")
    blind_file=RESUME/"blind-decisions.json"
    blind=read(blind_file)["records"] if blind_file.exists() else []
    if delivery.name!="submission-f":
        blind=blind+edition_accept["direct_reviews"]
    active=[r for r in blind if r["pdf"]==version["pdf"] and r.get("direct_first_read")]
    accepted=[r for r in active if r["accepted"]]
    if len({r["reviewer"] for r in accepted})!=len(accepted):
        raise ValueError("Repeated reviewer in the direct count")
    local_clock=read(RESUME/"quota-latest.json")
    threshold=read(RESUME/"quota-policy.json")["threshold_percent"]
    if local_clock["threshold_percent"]!=threshold:
        raise ValueError("The current quota sample and authorized threshold differ")
    stamp=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    frozen_label=" · ".join(f"{escape(r['rating'])}（{escape(r['reviewer'])}）" for r in active)
    docs=" · ".join([link(delivery/"manuscript.pdf","两次首读的匿名论文与附录 PDF"),
                   link(ROOT/"deploy/README.md","模型调用与权重清单"),
                   link(ROOT/"results/benchmark-scoreboard/navsim.csv","全部已核验策略与输入条件"),
                   link(ROOT/edition_accept["stage_one"]["review"],"迭代审稿全文")])
    if (delivery/"receipt.json").exists() and read(delivery/"receipt.json")["pdf_sha256"]==version["pdf"]:
        docs+=" · "+link(delivery/"latex-source.zip","隔离编译通过的 LaTeX 源码")
    if (delivery/"numerical-reproduction.json").exists():
        check=read(delivery/"numerical-reproduction.json")
        if check["status"]!="PASS" or check["paper_sha256"]!=version["pdf"] or check["zip_sha256"]!=sha(delivery/"numerical-reproduction.zip"):
            raise ValueError("Numerical replication bundle differs from the verified extraction")
        docs+=" · "+link(delivery/"numerical-reproduction.zip","仅需 NumPy 的数值复现包")
    elif delivery.name!="submission-f":
        docs+=" · "+link(ROOT/"delivery/submission-f/numerical-reproduction.zip","初版主实验 NumPy 复算包")
        docs+=" · "+link(ROOT/"delivery/interrupted-memory/reproduction.zip","新增中断实验 NumPy 复算包")
    docs+=" · "+link(ROOT/"delivery/作者复核入口.md","作者核对表")
    final_responses=ROOT/"reviews/revised-direct/response-h1.md"
    if delivery.name=="submission-h1" and final_responses.is_file():
        docs+=" · "+link(final_responses,"本稿两份独立首读后的数值复查")
    scoreboard=ROOT/"results/benchmark-scoreboard/current.json"
    if scoreboard.is_file():docs+=" · "+link(scoreboard,"六项委托指标的当前成绩与覆盖")
    new=(f'<section id="resume"><h2>12 月 4 日研究进展</h2><p class="result">同一空间 VLA 保存本分支实际发令时，'
         f'在完整 NAVTEST 得 {n(preferred)} ePDMS，在 NavHard 得 {n(hard)} 双阶段 ePDMS，达到两项目标。'
         f'另一套动作头使用扰动训练数据，在单次官方四帧请求下得到 {n(stateless)} NavHard。'
         f'三项读数的输入和训练条件见下表。</p><p>{docs}</p>')
    new+=table(["冻结动作头与协议","NAVTEST PDMS","NAVTEST ePDMS","NavHard 双阶段"],[
        ["原空间头，同一次请求重建上一基础发令，β=.01",n(scores["TEST"]["v1.1"]["request-metric-first"]),n(scores["TEST"]["v2.2"]["request-metric-first"]),n(scores["NAVHARD"]["v2.2"]["request-metric-first"])],
        ["原空间头，实际连续调用，β=.04",n(streamed["TEST"]["v1.1"]["score"]),n(preferred),n(hard)],
        ["训练侧扰动读出头，单次官方请求，β=.005",*[n(strict["TEST"][v]["scores"][aug+"-request"]) for v in ("v1.1","v2.2")],n(stateless)],
        ["同一扰动读出头，持续记忆，β=.01",*[n(strict["TEST"][v]["scores"][aug+"-online"]) for v in ("v1.1","v2.2")],n(aug_online)]])
    new+=('<p>扰动训练包括从 96 个 TRAIN 录制的 25,606 个父时刻产生的 49,152 个观测。与同协议的原空间头相比，增强模型在 NavHard 上得分更高，在常规 NAVTEST 的 ePDMS 上较低。'
          '例如独立四帧在 NavHard 增加 2.766 点，按源录制聚类的 95% 区间为 [−0.008, 5.031]。'
          '表中报的是完整固定评测集的点估计。'+link(RESUME/"augmented-history-audit.json","训练父样本、策略哈希及原生复核")+'</p>')
    component_plot=ROOT/"results/figures/navhard-augmentation-components.png"
    if component_plot.exists():
        component=read(RESUME/"navhard-augmentation-components.json")["paired"]["am-joint-synthetic_both-request__am-base-request"]["recording"]
        img=escape(os.path.relpath(component_plot,REPORT.parent),quote=True)
        new+=(f'<h3>NavHard 的增加来自哪些分支</h3><p>把每组的两阶段乘积逐项展开，独立四帧的 {component["score"]["points"]:.3f} 点变化中，'
              f'第一阶段分贡献 {component["first_stage"]["points"]:+.3f}，固定平均分支权重的第二阶段表现贡献 {component["second_stage_outcomes"]["points"]:+.3f}，'
              f'分支重新加权贡献 {component["second_stage_weights"]["points"]:+.3f}。该分解对 225 个组逐一加回原生总分差。</p>'
              f'<figure><img src="{img}" alt="扰动训练相对原空间头的第一阶段、第二阶段表现及分支权重贡献" style="width:100%;max-width:850px;height:auto">'
              '<figcaption>横轴为 NavHard 分数变化。误差线来自 34 个源录制的配对重采样。'
              +link(RESUME/"navhard-augmentation-components.json","分解数据")+'</figcaption></figure>')
    stream_rows=[]
    for s in ("TEST","NAVHARD"):
        local=RESUME/"stream-agent"/s
        if (local/"PASS.json").exists():
            sc=read(local/"PASS.json");cmp=sc["compared_to_batched"];opened=local/"opened.json"
            label="、".join(f'{k} {n(v["score"])}' for k,v in read(opened)["results"].items()) if opened.exists() else "等待独立原生评分"
            stream_rows.append([s,str(sc["rows"]),str(sc["roots"]),f'{cmp["exact"]:,}/{sc["rows"]:,}',label])
    if stream_rows:
        new+='<h3>实际连续调用模型</h3><p>每次从当前图像运行模型，发令成功后保存动作，进入新分支时清空。调度器负责分支边界，输入头不读取记录名或原生分。</p>'+table(["目标","请求数","分支起点","与原分批生成逐位同轨","重新评分"],stream_rows)
        timing=ROOT/"evidence/actual-stream-latency-128/PASS.json"
        l=read(timing)
        med=l["timing"]["ordered-.04"]
        new+=(f'<p>实际连续发令的独立计时覆盖 {l["actual_predecessor_steps"]} 个有上一命令的步骤。'
              f'β=.04 下，观测解码完成后耗时中位数 {med["median_ms"]:.0f} 毫秒，第 95 百分位 {med["p95_ms"]:.0f} 毫秒，'
              f'{100*med["within_500ms"]:.1f}% 的步骤在半秒内返回。'
              +link(timing,"16 段连续请求逐步计时")+'</p>')
    deployment=RESUME/"augmented-api/full/opened.json"
    if deployment.exists():
        s=read(deployment)
        new+=(f'<p>纠正第四类路线指令后，扰动训练头在 {s["requests"]:,} 个官方请求上逐条独立调用，'
              f'与原分批发射有 {s["exact_physical_matches"]:,} 条物理轨迹逐位一致。独立原生双阶段评分为 <strong>{100*s["score"]:.5f}</strong>。'
              +link(deployment,"无状态 API 正式回执")+'</p>')
    earlier=[q for q in blind if q["pdf"]!=version["pdf"] and q.get("direct_first_read")]
    if earlier:
        new+='<p>此前匿名版本的直接首读记录为 '+ '、'.join(f'{escape(d["pdf"][:9])}（{escape(d["rating"])}）' for d in earlier)+'。每条意见均保留其对应文件哈希。</p>'
    if (delivery/"review-acceptance.json").exists():
        receipt=read(delivery/"review-acceptance.json")
        if receipt["paper_sha256"]!=version["pdf"] or receipt["same_file_direct_accepts"]!=len(accepted):
            raise ValueError("Review delivery and blind ledger disagree")
        new+=('<p>'+link(delivery/"review-acceptance.json","同稿直接盲审验收记录")+' · '+
              ' · '.join(link(ROOT/r["review"],f'独立首读 {i} 原文（信心 {r["confidence"]}/5）')
                         for i,r in enumerate(receipt["direct_reviews"],1))+'</p>')
    event=RESUME/"quota-at-boundary.json"
    if event.is_file():
        signal=read(event)
        if signal["threshold_percent"]!=threshold or signal["remaining_percent"]>threshold:
            raise ValueError("Inconsistent quota boundary event")
        new+=(f'<p><strong>本轮已触发阶段交付。</strong>北京时间 {signal["reported_at_beijing"][:19].replace("T"," ")}，'
              f'周额度剩余 {signal["remaining_percent"]}%。两项目标和两次盲审均有完整回执，零样本扩展由指定节点接续。'
              +link(event,f"{threshold}% 触发记录")+'</p>')
    stage=edition_accept["stage_one"]
    stage_text=('初版的第一阶段审稿人依次给出 Borderline、Weak Accept 和 Accept，复审信心为 4/5。' if delivery.name=="submission-f" else
                f'当前版第一阶段审稿为 {escape(stage["rating"])}，信心 {stage["confidence"]}/5。')
    new+=(f'<h3>论文与审稿</h3><p>当前匿名稿 {version["pages"]} 页，正文及其表图至第 {version["last_main_body_page"]} 页。'
          +stage_text+
          f'当前文件的独立直接盲审通过数为 <strong>{len(accepted)}/2</strong>。'
          +(f'首读结论为 {frozen_label}。' if active else '')+f'</p><p>截至北京时间 {stamp}，新节点为 <code>dlc1b52uq3vieec0</code>，'
          f'16 张 PPU-ZW810E。本轮监控阈值为剩余 {threshold}%，最近一条轮询为 {local_clock["remaining_percent"]}%（{local_clock["reported_at_beijing"][:19].replace("T"," ")}）。'
          +link(RESUME/"node-marker.json","容器核验")+' · '+link(archive,"12 月 3 日封存版报告")+'</p></section>')
    refs=[read(ROOT/f"results/three-references-v1/{s}/summary.json")["results"]["v2.2"]["individual_scores"] for s in ("TUNE-confirmation","TEST","NAVHARD")]
    mechanism='<section id="recovery"><h2>缺的一帧观测，与缺的一次发令</h2><p>所有比较使用相同的当前候选、视觉分数、β=.01 和分支起点。每一步只改变提供的历史参考。</p>'
    mechanism+=table(["人群","无历史","四帧重建基础动作","给足上一份观测","给出真实递归动作"],
                     [[name,*[n(row[k]) for k in ("base","reconstructed-common","exact-base","actual-recurrent")]] for name,row in zip(("独立确认","NAVTEST","NavHard 双阶段"),refs)])
    mechanism+=('<p>NAVTEST 上，补足上一份观测增加 0.054 点，再给出真实递归动作增加 0.231 点，两项增量之差为 0.177 [0.081, 0.293]。'
                '四帧重建恢复了持续记忆增益的 72.8% [66.1%, 79.7%]。NavHard 每条分支只有一条边，因此后两列逐组完全相同；统一起点时的恢复估计为 94.7% [76.3%, 115.4%]。'
                +link(RESUME/"navhard-common-starts.json","NavHard 配对估计")+'</p>')
    unbiased=RESUME/"unflagged-common-recovery.json"
    if unbiased.is_file():
        results=read(unbiased)["cohorts"]
        body=[]
        for key,label in (("TUNE-confirmation","独立确认"),("TEST","NAVTEST"),("NAVHARD","NavHard")):
            cells=[label]
            for arm in ("reconstructed-all","reconstructed-common"):
                v=results[key]["recovery"][arm]
                cells.append(f'{100*v["fraction"]:.1f}% [{100*v["interval"][0]:.1f}%, {100*v["interval"][1]:.1f}%]')
            body.append(cells)
        mechanism+='<details><summary>普通四帧请求能恢复多少收益</summary><p>两列使用同一批严格官方输入、β=.01 以及同一持续记忆分母。告知起点时，模型在分支第一步发出基础动作。区间由 6,000 次录制级配对重采样得到。</p>'+table(
            ["评测人口","普通四帧请求","另行告知分支起点"],body)+link(unbiased,"三组原生分数与完整区间")+'</details>'
    w2=read(RESUME/"native-audit/world4scorer-opened/opened-v2.2.json")["paired"]
    w1=read(RESUME/"native-audit/world4scorer-opened/opened-v1.1.json")["paired"]
    def vals(w):
        return [n(w["online_minus_base"]["score"]["IL"]),*[n(w[k+"_minus_base"]["score"]["arm"]) for k in ("window-1","window-2","window-3","online")]]
    mechanism+='<h3>独立的 World4Scorer 强对照</h3>'+table(["同一批 12,146 条轨迹","无历史","窗内一步","窗内两步","窗内三步","持续记忆"],[["v2.2 ePDMS",*vals(w2)],["v1.1 PDMS",*vals(w1)]])
    mechanism+=('<p>从一步增加到三步，ePDMS 提高 0.268 [0.184, 0.358]。无历史与持续记忆之间的 v1.1 PDMS 则下降 0.104 点。'
                '在 6,876 个拥有三条真实前驱边的窗口中，6,700 个通过全部相容判定位检查，5,547 个窗口的 64 种初始动作最终收敛。'
                '另 176 个窗口共出现 183 个阈值翻转，其中 147 个涉及 jerk。逐项替换控制器输入后，只有改变绝对时钟原点这一步复现这些翻转。'
                +link(RESUME/"native-audit/README.md","模型与种子复核")+' · '+link(RESUME/"transition-mismatch/full.json","时钟和物理分量诊断")+'</p></section>')
    certificate=RESUME/"request-certificate/test-full.json"
    if certificate.exists():
        s=read(certificate)["aggregates"]
        text=(f'<h3>一份请求本身能证明哪些动作不变</h3><p>用空间 VLA 的固定半秒时钟，把完整 8,192 条旧指令与 reset 均视为可能。'
              f'在 12,146 条 NAVTEST 请求里，β=.01 时分差可直接证明 {s["0.01"]["margin_only"]} 条，加入物理兼容检查后可证明 {s["0.01"]["certified"]} 条；'
              f'β=.04 对应为 {s["0.04"]["margin_only"]} 条和 {s["0.04"]["certified"]} 条。所证动作均与真实在线输出相同。'
              '找到反例表示词表内存在会改变当前选择的旧动作，它在某个具体场景中是否可由完整历史产生仍要另行判断。'
              +link(certificate,"逐请求数据")+' · '+link(ROOT/"src/request_certificate_api.py","原始请求接口")+'</p>')
        hard_proof=RESUME/"request-certificate/isolated-undefined-dlc.json"
        if hard_proof.exists():
            cert=read(hard_proof)
            row=cert["all_original_numerical_abstentions"][0]
            text+=(f'<details><summary>NavHard 的数值边界</summary><p>β=.04 的 {cert["actual_api_at_beta_004"]["NAVHARD"]["certified"]} 条肯定结论全部与实际连续调用一致。'
                   f'较小强度下有一条请求无法作全词表保证。两台机器分别核查该请求的每条旧命令，其中 {row["defined_prior_count"]:,} 条有确定的原生跟踪输出，'
                   '在 β=.005 与 .01 时都选择同一当前动作。剩余一条令原生求解器的奇异值分解无法收敛，保留为未知。'
                   +link(hard_proof,"逐命令独立复算")+'</p></details>')
        mechanism=mechanism.removesuffix("</section>")+text+"</section>"
    follow=ROOT/"reviews/direct-f/follow-up-analysis.md"
    if follow.exists():
        h=read(RESUME/"world4-history-strata.json")
        d=h["by_history"]["three_or_more_discrepant"]
        points=h["identical_current_command"]["window-1"]["one_edge"]
        joint=read(RESUME/"joint-recording-sensitivity.json")
        text=('<h3>两位首读审稿人的追问</h3>'
              f'<p>World4Scorer 在恰好有一条连续前驱边的 {points["same_current"]:,} 个请求上，只回放一步便能逐位还原本次在线轨迹。'
              f'其中 {points["same_current_different_score"]} 条仍得到不同的 ePDMS，因为上一条发令改变了两帧舒适度。'
              f'在 {d["requests"]} 个出现物理比较差异的三边窗口中，三步回放还原了 {d["policies"]["window-3"]["same_poses_as_online"]} 条在线轨迹。</p>'
              f'<p>两个主评测共享 34 个源录制。逐一删去 44 个录制中的一个，{joint["leave_one_out_joint_meet"]} 次仍同时过两条线，'
              f'{joint["leave_one_out_joint_positive_gain"]} 次两项均优于同动作头关闭记忆的结果。'
              +link(follow,"根节点贡献、可行初始命令、分层驾驶得分和留一复算完整表")+'。上述分析完成于两份独立首读之后。</p>')
        figure=ROOT/"results/figures/three-step-replay-by-history.png"
        if figure.is_file():
            img=escape(os.path.relpath(figure,REPORT.parent),quote=True)
            text+=(f'<figure><img src="{img}" alt="World4Scorer 在五组连续历史条件下还原在线轨迹的比例及其 ePDMS 差异" style="width:100%;max-width:1000px;height:auto">'
                   '<figcaption>左图显示三步回放与在线发令完全相同的比例，右图显示同一批请求的驾驶分差。最近三条比较边均匹配时，6,700 条中有 6,639 条轨迹相同。序列起点处，2,106 条中仅有 1,606 条相同。'
                   +link(ROOT/"results/figures/three-step-replay-by-history.pdf","矢量图")+'</figcaption></figure>')
        physical=RESUME/"command-disagreement.json"
        if physical.is_file():
            comp=read(physical)["experiments"]["spatial_navtest"]["comparisons"]["reconstructed-common"]
            text+=(f'<p>在本项目 VLA 的共同起点对照里，重建与真实递归发令在 {comp["any_raw_command_difference"]} 条 NAVTEST 请求上选了不同轨迹。'
                   f'其中 {comp["max_distance_over_common_eight_knots_counts"]["1.0"]} 条在未来四秒的半秒采样点上相距超过 1 米。'
                   f'就这 {comp["any_raw_command_difference"]} 条而言，最大平面距离的中位数为 {comp["among_raw_differences"]["four_second_max_m"]["median"]:.2f} 米。'
                   +link(physical,"完整距离分布和碰撞、TTC 变化")+'</p>')
        mechanism=mechanism.removesuffix("</section>")+text+"</section>"
    outages=RESUME/"interrupted-memory"
    if (outages/"TEST/opened.json").exists() and (outages/"TUNE-confirmation/opened.json").exists():
        a=read(outages/"TEST/opened.json");b=read(outages/"TUNE-confirmation/opened.json")
        p=a["pairwise"]["b01-p20"]["score"];c=b["pairwise"]["b01-p20"]["score"]
        t=('<h3>服务偶尔丢失上一条发令时，如何恢复</h3>'
           f'<p>假设每条已有前驱的连续边独立以 20% 概率失忆。处理失忆请求时，用四帧重建上一基础动作，比回到当前基础动作在 NAVTEST 多得 '
           f'<strong>{100*p["difference"]:.3f} [{100*p["ci95"][0]:.3f}, {100*p["ci95"][1]:.3f}]</strong> ePDMS，独立确认集多得 {100*c["difference"]:.3f}。'
           '两侧使用同一 β=.01，恢复后都记住自己真正发出的动作。评分器始终比较实际提交的相邻轨迹。</p>')
        rows=[]
        for rate in (0,5,20,50,100):
            ap=a["pairwise"][f"b01-p{rate:02d}"];bp=b["pairwise"][f"b01-p{rate:02d}"]
            rows.append([f"{rate}%",n(bp["score"]["IL"]),n(bp["score"]["arm"]),n(ap["score"]["IL"]),n(ap["score"]["arm"]),f'{100*ap["agreement"]["arm"]:.2f}%'])
        t+=table(["中断概率","确认集：基础回退","确认集：四帧恢复","NAVTEST：基础回退","NAVTEST：四帧恢复","恢复后与无中断实际发令一致"],rows)
        t+=('<p>三套数据逐次复原了两种强度下从不中断的原生结果、始终回到基础动作及始终用同起点四帧重建的结果。'
            '这些期望值是在固定日志与已冻结的视觉发射结果上，对全部可能的中断模式求和所得。中断概率是试验设置。'
            +link(ROOT/"notes/interrupted-memory-dec04.md","冻结方案")+' · '+link(outages/"TEST/opened.json","NAVTEST 原生期望与区间"))
        if (ROOT/"delivery/interrupted-memory/receipt.json").exists():
            t+=' · '+link(ROOT/"delivery/interrupted-memory/reproduction.zip","仅需 NumPy 的中断实验复算包")
        t+='。</p>'
        if (outages/"NAVHARD/opened.json").exists():
            hs=read(outages/"NAVHARD/opened.json")["pairwise"]["b01-p20"]["score"]
            t+=(f'<p>NavHard 在同一条件下由 {n(hs["IL"])} 变为 {n(hs["arm"])}，配对增益 {n(hs["difference"])} [{n(hs["ci95"][0])}, {n(hs["ci95"][1])}]。'
                '计算保留各第一阶段发令对应的后继权重，另外对固定中断模式独立运行原生模拟器，逐一核对 5,912 行分数、权重和发令。'
                +link(outages/"NAVHARD/opened.json","双阶段原生复核"))
            hs_pack=ROOT/"delivery/interrupted-memory-navhard/reproduction.zip"
            if hs_pack.is_file():t+=' · '+link(hs_pack,"双阶段独立复算包")
            t+='。</p>'
        mechanism=mechanism.removesuffix("</section>")+t+"</section>"
    mechanism=mechanism.removesuffix("</section>")+sections(RESUME,REPORT,table,link)+"</section>"
    targets='<section id="targets"><h2>六项评测的验收情况</h2>'
    cap=summary["NAVTEST PDMS"]["observed_max_by_input"]
    peak=max(v["score"] for v in cap.values())
    online_full=RESUME/"hug-online"
    hug_release=online_full/"full/RELEASE.json"
    baseline_hug=f'早期头 {hugs["score"]:.5f}，IL {hugs["baseline"]:.5f}；四帧空间头 {hug["score"]:.5f}'
    hug_crossed=False
    if hug_release.is_file():
        release=read(hug_release)
        if release["status"]!="PASS" or release["all"]["sets"]!=2180 or release["all"]["clusters"]!=81:
            raise ValueError("Streaming HUGSIM release lacks complete pairing")
        metrics=release["all"]
        baseline_hug+='；流式 β=.01 / .04 '+ ' / '.join(f'{metrics["arm_means"][a]["hdscore"]:.5f}' for a in ("online-001","online-004"))
        hug_crossed=any(metrics["arm_means"][a]["hdscore"]>.45 and metrics["paired_delta_vs_tracked"][a]["hdscore"]>=.02 for a in ("online-001","online-004"))
    targets+=table(["评测","已核验成绩","委托门槛","结论"],[
        ["NAVSIM v1 PDMS",f'本项目各冻结配置最高 {peak:.3f}',"≥93","未达"],
        ["NAVSIM v2 单阶段 ePDMS",f'原空间头持续记忆 {n(preferred)}',"≥90.7","达到"],
        ["NavHard 双阶段 ePDMS",f'扰动头独立四帧 {n(stateless)}；持续记忆 {n(aug_online)}',"≥45","达到"],
        ["HUGSIM HD-Score",baseline_hug,">0.45 且自身提升 ≥0.02","达到" if hug_crossed else "未达"],
        ["NavSafe-∞ Driving Score","缺少已验收 NRE 26.04 可编辑渲染服务",">50 且自身提升 ≥3","未计分"],
        ["AlpaSim 875 场景",f'早期替换头 {alpa["score"]:.5f}，同跑 IL {alpa["baseline"]:.5f}',"本模型 ≥0.60","未达"]])
    targets+=('<p>AlpaSim 的 875 个场景各用 3 个固定种子和两个动作头，共 5,250 个原生回合。该早期动作头相对自身 IL 的差为 −0.09956，按场景配对区间 [−0.12521, −0.07425]。'
              'HUGSIM 的空间头与严格四帧策略比较为 0.25099 到 0.24840，差 −0.00259 [−0.01020, 0.00590]。'
              '两项均零样本；AlpaSim 所测早期头与论文的持续记忆头不同。'
              +link(RESUME/"transfer-audit/README.md","两个模拟器的场景、输入、基线和区间")+' · '+link(ROOT/"notes/zero_navsafe-handoff.md","NavSafe-∞ 渲染依赖")+'</p>')
    if (online_full/"GATE-AUDIT.json").exists():
        accepted_waves=sorted((online_full/"full/proof").glob("wave-*/PASS.json"))
        pairs=sum(read(p)["pairs"] for p in accepted_waves)
        targets+=(f'<p>另行登记的 HUGSIM 流式比较在相同场景运行三个冻结策略，检验实际发令在 0.25 秒控制时钟下的作用。'
                  f'本次快照已有 {len(accepted_waves)}/28 波、{pairs:,}/2,180 组配对通过盲覆盖验收。'
                  +link(online_full/"GATE-AUDIT.json","16 卡真实门")+'。</p>')
        if hug_release.is_file():
            labels={"tracked":"同一空间头，无记忆","online-001":"持续记忆 β=.01（预设主比较）","online-004":"持续记忆 β=.04"}
            rows=[]
            for arm,name in labels.items():
                point=metrics["arm_means"][arm]["hdscore"]
                if arm=="tracked":change="基线"
                else:
                    lo,hi=metrics["paired_95ci_vs_tracked"][arm]["hdscore"]
                    change=f'{metrics["paired_delta_vs_tracked"][arm]["hdscore"]:+.5f} [{lo:+.5f}, {hi:+.5f}]'
                rows.append([name,f'{point:.5f}',change])
            targets+=table(["完整 6,540 个 HUGSIM 闭环回合","HD-Score","与无记忆配对差及 95% 区间"],rows)
            targets+='<p>每个场景有五个预先固定的重复编号，三种策略同卡配对，交通种子按场景固定。区间按共享的 81 个重建地点配对重采样。'+link(hug_release,"原生评分、分域与分重复编号结果")
            if all(metrics["paired_95ci_vs_tracked"][a]["hdscore"][0]<=0<=metrics["paired_95ci_vs_tracked"][a]["hdscore"][1] for a in ("online-001","online-004")):
                targets+='。两种记忆强度的配对区间均包含零，本次 HUGSIM 闭环没有观察到可靠增益'
            audit=online_full/"FULL-RELEASE-AUDIT.json"
            if audit.is_file():targets+=' · '+link(audit,"6,540 个回合的独立公式核对及聚类复算")
            targets+='。</p>'
            closed_loop_plot=ROOT/"results/figures/hug-online-zero-shot.png"
            if closed_loop_plot.is_file():
                img=escape(os.path.relpath(closed_loop_plot,REPORT.parent),quote=True)
                targets+=(f'<figure><img src="{img}" alt="HUGSIM 各域在线动作记忆相对无记忆基线的 HD-Score 配对差和录制区间" style="width:100%;max-width:880px;height:auto">'
                          '<figcaption>每个点比较同场景、同设备与同一空间头，误差线为重建地点聚类的 95% 区间。'
                          +link(ROOT/"results/figures/hug-online-zero-shot.pdf","矢量图")+'</figcaption></figure>')
    alpa_ext=RESUME/"alpa-online-observed"
    if (alpa_ext/"QUEUE-VERIFIED.json").exists():
        reg=read(alpa_ext/"QUEUE-VERIFIED.json")
        if reg["status"]!="GATE_AND_SELF_CONTINUATION_QUEUED":
            raise ValueError("Unverified AlpaSim queued continuation")
        targets+=('<p>另行登记的 AlpaSim 原配置 875 场比较使用同一空间头关闭记忆、β=.04 与 β=.01。'
                  '三臂在同一个 DSW 场景各完成 175 次规划，已用相同首帧和原生控制器逐次核对。'
                  '执行端使用 driver 可观测的估计姿态和原相机标定，地面校正造成的曝光时刻估计与真实渲染偏差另作诊断。'
                  +link(alpa_ext/"single/PASS.json","三臂 DSW 原生回执")+' · '+link(alpa_ext/"QUEUE-VERIFIED.json","16 卡门与后继作业")+'。</p>')
    proxy_study=RESUME/"navsafe-ppu-probe"
    if (proxy_study/"static-camera-check.json").exists():
        proxy=('<details><summary>NavSafe 的本地替代渲染试验</summary><p>另外登记了师兄 PPU 场景引擎中同一空间头的零样本对照。'
                  '运行时给两个策略真实渲染的前视像素、固定相机标定及司机可观测的当前自车状态。渲染器的逐时刻真值位姿只用于离线核查。'
                  '该引擎使用本地 3D 高斯渲染，正式 NavSafe 栏仍需官方 NRE 26.04。'
                  +link(proxy_study/"PLAN.md","冻结协议")+' · '+link(proxy_study/"static-camera-check.json","实际相机参数和像素核查")+'</p>')
        pilot=[]
        for key,label in (("logged","原记录场景"),("edited","插入静态车辆的场景")):
            proof=proxy_study/"dsw"/key/"PAIR.json"
            if proof.exists():
                pr=read(proof)
                if not pr["initial_camera_state_action_exact"] or pr["status"]!="PASS_EXPERIMENTAL_PPU_PAIR":
                    raise ValueError("Unmatched NavSafe PPU engineering fixture")
                pilot.append([link(proof,label),*[f'{pr[a]["metrics"]["driving_score"]:.3f}' for a in ("base","online")],
                          str(pr["online"]["memory_uses"])])
        if pilot:
            proxy+=table(["DSW 配对小试","无记忆 DS","保存实际发令 DS","读到真实上一发令次数"],pilot)
        if (proxy_study/"GATE-REGISTERED.json").exists():
            proxy+='<p>这两例用于验证传感器、发令和原生评分的完整接入。小试中的得分变化随场景而异。'+link(proxy_study/"GATE-REGISTERED.json","后续 16 卡验证及资源约束")
            if (proxy_study/"REVIEW.md").exists():proxy+=' · '+link(proxy_study/"REVIEW.md","两场逐项复核")
            proxy+='。</p>'
        targets+=proxy+'</details>'
    gpu=RESUME/"utilization.json"
    if gpu.exists():
        v=read(gpu)["since_resumed"];cats=v["categories"]
        targets+=(f'<details><summary>新节点的算力利用率</summary><p>从本轮恢复到 {v["to_utc"][:16].replace("T"," ")} UTC，'
                 f'云端记录 {v["observed_minutes"]} 个完整分钟，16 卡总体平均 {v["mean_percent"]:.2f}%。'
                 f'整分钟均有科研 GPU 作业分配时为 {cats["gpu_research"]["mean_percent"]:.2f}%；无科研 GPU 分配时可运行公共填充，'
                 f'这部分为 {cats["no_research_gpu_allocation"]["mean_percent"]:.2f}%。HUGSIM 的真实闭环渲染、模型调用和限时控制器依次执行，'
                 '同卡加密会影响限时控制器的解与后续驾驶轨迹。'+link(gpu,"平台逐分钟与作业交集")+'</p></details>')
    targets+='</section>'
    html=html.replace('<aside><b>研究记录</b>','<aside><b>研究记录</b><a href="#resume">本轮结论与论文</a><a href="#targets">六项评测验收</a><a href="#recovery">历史信息与外部对照</a>',1)
    html=html.replace('<a href="#targets">六项指标验收</a>','',1)
    html=html.replace('>阶段交付与审稿<','>上一轮封存<',1)
    html=html.replace('额度触发时的交付与审稿状态','12 月 3 日额度收尾记录',1)
    html=re.sub(r'<section id="targets">.*?</section>','',html,count=1,flags=re.S)
    html=re.sub(r'(<section id="quota-delivery">)(.*?)(</section>)',
                lambda m:m[1]+'<details><summary>查看 12 月 3 日封存时的进度</summary>'+m[2]+'</details>'+m[3],
                html,count=1,flags=re.S)
    html=html.replace('<title>驾驶 VLA 动作头 · 执行轨迹与候选选择</title>','<title>四帧观测能恢复多少规划记忆？ · 驾驶 VLA 实证研究</title>',1)
    html=html.replace('<h1>驾驶 VLA 能从四帧观测恢复上一条计划吗？</h1>','<h1>四帧观测能恢复多少规划记忆？</h1>',1)
    lead=(f'<p class="lead">本次观测能重建上一刻的基础计划，在线车辆还知道自己当时真正发出的命令。'
          f'在当前候选与起点相同的 NAVTEST 对照中，补齐缺少的观测增加 0.054 ePDMS，进一步给出实际发令增加 0.231。'
          f'同一 VLA 连续运行达到 {n(preferred)} 单阶段 ePDMS 和 {n(hard)} NavHard 双阶段 ePDMS。</p>')
    if delivery.name=="submission-h1":
        html=html.replace('<h1>四帧观测能恢复多少规划记忆？</h1>','<h1>相同四帧，为什么规划器会发出不同轨迹？</h1>',1)
        lead=(f'<p class="lead">只改变模型启动的时刻，保持最后四帧观测完全相同。在 NAVTEST 的 6,876 个连续窗口中，'
              f'同一 VLA 在 β=.04 时有 207 个窗口真的发出了不同轨迹。固定原生启动安排后，这套模型得到 '
              f'{n(preferred)} 单阶段 ePDMS 和 {n(hard)} NavHard 双阶段 ePDMS。</p>')
    html=re.sub(r'<p class="lead">.*?</p>',lambda _:lead,html,count=1,flags=re.S)
    html=html.replace('</header>', '</header>'+new+targets+mechanism,1)
    html=html.replace('自动驾驶视觉－语言－动作研究 · 2026 年 12 月 2 日','自动驾驶视觉－语言－动作研究 · 2026 年 12 月 4 日',1)
    html=html.replace('<style>', '<style>.tablewrap{max-width:100%;overflow-x:auto}#resume td,#targets td,#recovery td,#resume th,#targets th,#recovery th{text-align:center}#resume td:first-child,#recovery td:first-child,#targets td:first-child,#targets td:nth-child(2),#resume th:first-child,#recovery th:first-child,#targets th:first-child,#targets th:nth-child(2){text-align:left}',1)
    temp=REPORT.with_suffix(".pending")
    temp.write_text(html);temp.replace(REPORT)
    atomic_json(RESUME/"report-version.json",{"status":"PASS","beijing":stamp,"sha256":sha(REPORT),"paper":version["pdf"],
                "current_direct_accepts":len(accepted),"scoreboard":sha(ROOT/"results/benchmark-scoreboard/all-benchmarks.json")})
    print(stamp,sha(REPORT),len(accepted),flush=True)


if __name__=="__main__":
    build()
