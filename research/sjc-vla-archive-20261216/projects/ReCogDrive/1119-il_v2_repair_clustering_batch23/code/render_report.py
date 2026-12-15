"""Render the Batch 23 research report from independently accepted measurements."""
import argparse
from collections import Counter
from html import escape
import json
import os
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
REPORT = WORK/"doc/work-output"/ROOT.name/"repair_clustering.html"

NAMES = {"spherical_k32":"球面 K-means K32", "spherical_k48":"球面 K-means K48",
         "average_k32":"平均链接 K32", "ward_k32":"Ward K32", "ward_k48":"Ward K48",
         "gmm_k32":"对角高斯混合", "dbscan_k11":"DBSCAN", "dbscan_match_all_k11":"球面 K11，全配对",
         "dbscan_match_retained_k11":"球面 K11，DBSCAN 保留配对"}


def read(path):
    return json.loads(Path(path).read_text())


def number(x, digits=4):
    return f"{x:.{digits}f}"


def link(record, label):
    path = record["path"] if isinstance(record,dict) else str(record)
    return f'<a href="{escape(os.path.relpath(path,REPORT.parent),quote=True)}">{escape(label)}</a>'


def table(columns, rows):
    head = ''.join(f'<th scope="col">{s}</th>' for s in columns)
    body = ''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def format_effect(v):
    confidence = next(reversed(v["interval"]))
    low, high = v["interval"][confidence]
    return f'{v["mean"]:+.4f} [{low:+.4f}, {high:+.4f}] · {float(confidence):.2%}'


def percent(x):
    return "—" if x is None else f"{x:.1%}"


def formation_tables(formation_path, rows):
    formation = read(formation_path)
    comparison = {r["name"]:r for r in formation["relative_to_spherical"]}
    banks, clusters = [], []
    for bank in formation["banks"]:
        name = NAMES[bank["name"]]
        pair = comparison[bank["name"]]
        groups = bank["groups"]
        banks.append([name, bank["K"], percent(bank["active_training_coverage"]),
                      min(r["pairs"] for r in groups), max(r["pairs"] for r in groups),
                      sum(r["weak_support"] for r in groups), number(pair["ARI_on_common_active"],3),
                      number(pair["nearest_spherical_cosine_median"],3)])
        for r in groups:
            clusters.append([name,r["slot"],r["pairs"],r["sessions"],percent(r["maximum_source_session_share"]),
                number(r["D48_mean_direction_length"],3),number(r["physical_RMS"],3),
                r["nearest_other_slot"],number(r["nearest_other_physical_cosine"],3)])
    metrics = table(["分组","K","有方向配对覆盖","最小簇","最大簇","弱支持簇","与球面分组 ARI","最近球面偏置余弦中位数"],banks)
    detail = table(["分组","槽位","配对","会话","最大会话占比","D48 平均方向长度","物理 RMS","最近槽位","余弦"],clusters)
    operators = []
    for row in rows:
        if row["design"] != "selected":
            continue
        bank = read(row["library"]["path"])
        counts = Counter(r["method"] for r in bank["entries"])
        screen = read(bank["operator_choices"]["path"])
        supported = [r["Jaccard"] for r in bank["entries"] if r.get("Jaccard") is not None]
        operators.append([NAMES[row["group"]], counts["translation"],counts["covariance_alignment"],
            counts["gaussian_ot"],counts["mlp"],sum(x<.5 for x in supported),
            sum(r["chosen"]!=r["inside_only"] for r in screen["choices"] if "inside_only" in r),
            link(bank["operator_choices"],"留折收益与损伤")])
    ops = table(["分组","平移","协方差对齐","高斯 OT","MLP","低重叠匹配","加入组外约束后改选的折内簇","筛选记录"],operators)
    return metrics, detail, ops


def training_cost_table(rows):
    costs = []
    for row in rows:
        if row["bank_reused"]:
            continue
        for seed in row["seeds"]:
            config = read(seed["config"]["path"])
            root = Path(config["workflow_root"])
            label = [NAMES[row["group"]],"全平移" if row["design"]=="translation" else "逐簇选算子",seed["seed"]]
            for stage,folder in (("A","runs"),("F","scorers")):
                p = root/folder/config["name"]/"formal/B21_COST_AND_COURSE_ACCEPTANCE.json"
                if not p.is_file():
                    assert stage=="A" and (config.get("reused_A") or seed["reused_B22_already_matched"])
                    costs.append(label+[stage,"复用","—","—","—","—","—","—","—","—"])
                    continue
                d = read(p)
                assert d["world"]==16 and not d["engineering_only"]
                memory = d.get("peak_GPU_allocated_bytes",d.get("peak_GPU_bytes"))
                costs.append(label+[stage,"历史实测" if seed["reused_B22_already_matched"] else "本批实测",
                    number(d["allocated_GPU_hours"],2),number(d["training_wall_hours"],3),
                    number(d["CPU_seconds"]/3600,2),f'{d["global_optimizer_updates"]:,}',
                    f'{d["valid_scene_exposures"]:,}',f'{d["candidate_exposures"]:,}',
                    number(memory/(2**30),2),link(p,"计数及证据")])
    return table(["分组","算子","种子","阶段","来源","GPU-h","墙钟（h）","CPU-h","更新","场景曝光","候选曝光",
        "单卡峰值（GiB）","证据"],costs)


def report(results, out, deployment_path):
    source = read(results)
    assert source["status"] == "PASS_B23_FULL_SCIENTIFIC_WORKFLOWS"
    allrows = source["rows"]
    cuts = read(ROOT/"screening/hierarchy_v1/decision/COMPLETE.json")
    main, alternative, oracle, seeds = [], [], [], []
    ordinary = []
    scale = source["paired_TEST_effects"]
    for row in allrows:
        n = row["group"]
        title = NAMES.get(n, n.replace("average","平均链接").replace("ward","Ward").replace("_k"," K"))
        method = "全平移" if row["design"]=="translation" else "逐簇选算子"
        m = row["means"]
        name = link(row["library"],title)
        label = [name,row["K"],method]
        bank = read(row["library"]["path"])
        coverage = sum(g["pairs"] for g in bank["groups"])/bank["fit_pairs"]
        line = label+[percent(coverage)]+[f'{m[p]["score"]:.4f} ± {m[p]["sample_SD"]:.4f}' for p in ("TRAIN","TUNE","TEST")]
        line += [f'{m["TEST"]["delta"]:+.4f}']
        if n in ("spherical_k32", "average_k32","ward_k32","gmm_k32") and row["design"]=="translation":
            effect = scale.get(n+"|translation|vs_spherical")
            main.append(line+[format_effect(effect) if effect else "比较基准"])
        else:
            effect = scale.get(n+"|operator_effect" if row["design"]=="selected" else n+"|translation|vs_spherical")
            alternative.append(line+[format_effect(effect) if effect else "—"])
        oracle.append(label+[number(m[p]["joint_S0_oracle"]) for p in ("TRAIN","TUNE","TEST")]
                      +[number(m["TEST"]["S0"]),number(m["TEST"]["S0_selection_gap"])])
        for s in row["seeds"]:
            ref = s["population"]["TEST"]["evaluation"]
            seeds.append(label+[s["seed"],f'E{s["epoch"]}']+[number(s["population"][p]["score"]) for p in ("TRAIN","TUNE","TEST")]
                         +[link(ref,"逐场景证据")])
        for idx,cohort in enumerate(row["seeds"][0]["population"]["TEST"]["cohorts"]):
            summaries = [s["population"]["TEST"]["cohorts"][idx] for s in row["seeds"]]
            ordinary.append(label+[cohort["cohort"],cohort["scenes"],
                percent(mean(s["intervention_rate"] for s in summaries)),
                percent(mean(s["harm_rate"] for s in summaries)),
                f'{mean(s["mean_gain"] for s in summaries):+.4f}',
                f'{mean(s["net_population_gain"] for s in summaries):+.4f}'])
    effect = [v for k,v in scale.items() if k.endswith("operator_effect")]
    useful = sum(1 for d in effect if d["interval"]["0.95"][0]>0)
    compatible = sum(1 for d in effect if d["interval"]["0.95"][0]>=-.10 and d["interval"]["0.95"][1]<=.10)
    base = next(r for r in allrows if r["group"]=="spherical_k32" and r["design"]=="translation")
    best = max(allrows,key=lambda r:r["means"]["TEST"]["score"])
    metrics = base["means"]["TEST"]
    best_label = NAMES.get(best["group"],best["group"])
    geometry, cluster_detail, operators = formation_tables(ROOT/"acceptance/GEOMETRY_V2.json",allrows)
    feedback_path = ROOT/"acceptance/S0_BEHAVIOR_COMPLETE.json"
    feedback = read(feedback_path)
    behavior, conditional = [], []
    for row in feedback["rows"]:
        test = row["population"]["TEST"]
        displacement = [mean(values) for values in zip(*test["expert_mean_abs_endpoint_delta"],strict=True)]
        behavior.append([NAMES[row["group"]],"全平移" if row["design"]=="translation" else "逐簇选算子",
            percent(test["positive_local_opportunity"]),percent(test["multiple_positive_within_one_point"]),
            number(test["mean_best_local_gain"]),percent(test["policy_conditional_statistics"][0]["local_opportunity_missed"]),
            *(number(x,3) for x in displacement)])
        for slot in row["TEST_conditional_slots_vs_translation"]:
            cosine = slot["cosine_median_with_translation"]
            conditional.append([NAMES[row["group"]],slot["slot"],slot["operator"],number(slot["mean_physical_RMS"],3),
                "—" if cosine is None else number(cosine,3), percent(slot["fraction_of_zero_shifts"]),
                *(number(x,3) for x in slot["mean_abs_endpoint_delta_vs_translation"])])
    behavior_table = table(["分组","算子","有可修机会","多个正收益近最优专家","最佳局部增益","Base<70 漏掉机会",
        "绝对纵向差（m）","绝对横向差（m）","绝对航向差（rad）"],behavior)
    conditional_table = table(["分组","槽位","算子","平均物理 RMS","方向余弦中位数","零位移比例",
        "绝对纵向差（m）","绝对横向差（m）","绝对航向差（rad）"],conditional)
    matching = []
    for key,value in scale.items():
        group,metric,*reference = key.split("|")
        if metric == "operator_interaction":
            matching.append([NAMES[group],"逐簇算子增量减球面算子增量",format_effect(value)])
        elif metric == "K_growth_interaction":
            matching.append([NAMES[group],"Ward 的 K32→K48 增量减球面同段增量",format_effect(value)])
        elif reference and reference[0] not in ("vs_spherical",):
            matching.append([NAMES[group],f'{"全平移" if metric=="translation" else "逐簇选算子"}对 {NAMES[reference[0][3:]]}',format_effect(value)])
    comparisons = table(["配置","匹配比较","TEST 配对差与区间"],matching)
    k_capacity = {"spherical_k32", "spherical_k48", "ward_k32", "ward_k48"}
    k_rows = []
    for row in allrows:
        if row["group"] in k_capacity and row["design"] == "translation":
            test = row["means"]["TEST"]
            k_rows.append([NAMES[row["group"]],row["K"],number(test["joint_S0_oracle"]),
                number(test["S0_selection_gap"]),f'{test["score"]:.4f} ± {test["sample_SD"]:.4f}'])
    k_compare = table(["比较","完整 TEST 三种子配对差"],[
        ["球面 K48 − 球面 K32",format_effect(scale["spherical_k48|translation|vs_spherical"])],
        ["Ward K48 − Ward K32",format_effect(scale["ward_k48|translation|vs_ward_k32"])],
        ["Ward K48 − 球面 K48",format_effect(scale["ward_k48|translation|vs_spherical_k48"])],
        ["Ward 扩容增量 − 球面扩容增量",format_effect(scale["ward_k48|K_growth_interaction"])],
    ])
    k_evidence = ("球面和 Ward 自身扩到 K48 后均有提升。球面 K48 达到和 Ward K48 接近的点估计，"
                  "S0 上限也相近，支持多给候选是本批提升的重要来源。"
                  "同 K48 的配对区间包含零，且一端超出预设的 ±0.10，"
                  "当前精度下仍无法确认两者等效。")
    benchmark = read(deployment_path) if deployment_path else None
    assert benchmark is not None
    score_by_bank = {read(row["library"]["path"])["name"]:row["means"]["TEST"]["score"] for row in allrows}
    latency = table(["配置","三种子 TEST","单卡 P50（ms）","P95（ms）","峰值显存（GiB）","显式构造区间 P50（ms）","证据"],
                    [[r["name"],number(score_by_bank[r["name"]]),number(r["P50_ms"],2),number(r["P95_ms"],2),number(r["peak_allocated_GiB"],2),
                      number(r["expert_construction_instrumented_span_P50_ms"],3),
                      link(r["receipt"],"实测记录")] for r in benchmark["rows"]])
    panel = table(["树","K","合并高度区间","S0 联合 Oracle","簇内最少配对","回看证据"],
                 [[r["method"],r["K"],"—".join(number(v,6) for v in r["height"]),number(r["oracle"]),
                   min(g["pairs"] for g in r["clusters"]),link(r["values"],"TRAIN 面板")]
                  for r in cuts["all_cuts"]])
    finalcuts = "，".join(f'{x["method"]} 选 K{x["K"]}' for x in cuts["winners"])
    costs_path = ROOT/"acceptance/COST_COMPLETE.json"
    costs = read(costs_path)
    stage_labels = {
        "engineering":"工程核验", "training_side_bank_screen":"切点及算子筛选", "full_S0_feedback":"正式全候选 S0",
        "S0_table_and_joint_oracle":"反馈合并与联合 Oracle", "A_training":"三步辅助模型训练", "F_training":"选择器训练",
        "TRAIN_TUNE_auxiliary_preview":"训练及验证候选摘要", "TEST_auxiliary_preview":"测试候选摘要",
        "TUNE_model_selection":"验证与选模", "full_TRAIN_TEST_or_preparation":"完整终评与配置准备",
        "deployment_measurement":"原图部署测量", "other":"其他"}
    cost_table = table(["过程","完成任务","异常任务","新增 GPU-h","累计任务墙钟（小时）"],
        [[stage_labels.get(k,k),v["success"],v["failed"],number(v["GPU_hours"],2),number(v["wall_seconds"]/3600,2)]
         for k,v in costs["stages"].items()])
    utilization = table(["实例","占卡 GPU-h","累计利用率（%）","监控覆盖（%）","统计截止"],
        [[v["instance_id"],number(v["GPU_hours"],2) if v["GPU_hours"] is not None else "—",
          number(v["average_percent"],2) if v["average_percent"] is not None else "—",
          number(v["coverage_percent"],2) if v["coverage_percent"] is not None else "—",v["as_of"]]
         for v in costs["per_node_platform_average"]])
    headers = ["分组","K","算子","配对覆盖","TRAIN 均值 ± SD","TUNE 均值 ± SD","TEST 均值 ± SD","相对 Base","配对 TEST 差与区间"]
    sections = [
      ("matched","固定 K32 比较",f'<p>同为32个专家时，Ward 和 GMM 较球面基准的点估计小幅提高，平均链接偏低。三组调整后的区间均跨零，当前证据不足以确认哪种 K32 分组更好。</p><p>四组共用2,386对真实配对、D48、干预位置和力度，每簇沿用同一平移公式。</p>{table(headers,main)}'),
      ("capacity","Ward K48 的同数量对照",f'<p>{k_evidence}</p>{table(["配置","K","TEST S0 Oracle","S0 上限差","五噪声 TEST 均值 ± SD"],k_rows)}{k_compare}<p>四套均为全平移。扩容同时改变簇成员和候选库，结论适用于本批这两种构库方法。</p>'),
      ("operators","算子、切点与密度分组",f'<p>逐簇筛选大多保留平移。三套实际换过算子的库，普通 TEST 的变化区间均位于 ±0.10 内。{useful} 组的算子增量在95%配对区间内为正。{compatible} 组的区间完整落在 ±0.10 内，其中包括等价复用组。层次截断由同一训练面板选出，{finalcuts}。</p><p>DBSCAN 标记了46.6%来源配对为噪声。全配对的球面 K11 较球面 K32 低0.2875分。限定为 DBSCAN 同样的来源样本后，再换成 DBSCAN 的点估计低0.1508分，配对区间跨零。较少候选的影响已得到支持，筛掉来源样本与改用密度分组的独立影响仍有不确定性。</p>{table(headers,alternative)}{comparisons}<details><summary>展开全部层次切点和算子筛选</summary>{panel}{operators}</details>'),
      ("geometry","配对分组和物理修复方向",f'<p>成员一致性用共同覆盖配对上的调整兰德指数衡量，方向相似度比较实际施加的384维偏置。弱支持指少于20对或少于4个会话。</p>{geometry}<details><summary>展开每簇来源与方向相似度</summary>{cluster_detail}</details><details><summary>条件算子实际改动了什么</summary><p>在完整 TEST 的同一批输入上比较被替换槽位与原平移，对照实际物理偏置和 S0 轨迹响应。</p>{conditional_table}</details>'),
      ("oracle","库的修复机会和选择损失",'<p>联合 Oracle 的每一条相邻链都使用实际 S0 轨迹及相邻帧舒适性。普通 S0 和同噪声上限相减，衡量选择损失。五噪声普通成绩见上表。</p>'+table(["分组","K","算子","TRAIN Oracle","TUNE Oracle","TEST Oracle","普通 TEST S0","TEST S0 上限差"],oracle)+
        f'<p>用单场景替换和 Base 邻帧计算局部增益。正收益阈值为0.001分，距局部最优1分以内记为近最优。表中漏修以本来至少有一个正收益专家的低分场景为分母。位移和航向取相对 Base 的轨迹终点绝对差。</p>{behavior_table}<details><summary>展开五噪声政策在不同 Base 分组的表现</summary>{table(["分组","K","算子","Base 分组","场景","干预比例","误伤比例","组内净增益","全体净增益贡献"],ordinary)}</details><p>{link(feedback_path,"三集合局部统计与逐专家轨迹响应")}</p>'),
      ("deployment","原图端到端部署",'<p>采用相同的128例原图和状态，暖机32次，单请求计时5轮。各库用 TUNE 代表权重实测，球面参照为已冻结的第22批匹配配置。端到端从 JPEG 字节和状态可用起算，磁盘预读另有记录。显式构造区间为投影、映射、回写等带计时的构造步骤之和。可预存的全平移偏置采用快速路径。</p>'+latency),
      ("cost","实验开销与资源",
       f'<p>各阶段累计的是实际任务分配时间和设备数。历史复用资产见种子与库的来源记录，工程核验与失败单列。</p>{cost_table}<details><summary>展开每组训练的实测成本及曝光</summary>{training_cost_table(allrows)}</details><details><summary>展开四个实例的占卡累计统计</summary>{utilization}<p>监控覆盖未满时，表内累计均值按可确认的下界报告。时间窗口截止于成本验收取样。{link(costs_path,"完整开销清单")}</p></details>'),
      ("evidence","训练种子与复核",
        f'<p>TRAIN／TUNE／TEST 分别覆盖 85,813／17,475／12,146例。A 固定四轮，F 根据完整 TUNE E0—E4 的五噪声成绩冻结轮次。模型只用 S0 决定专家，同一修法在五个真实噪声下执行，之后复核相邻关系。区间按 TEST 会话整体重采5,000次，描述已训练三种子的样本波动。</p><details><summary>展开每种子的全部结果</summary>{table(["分组","K","算子","训练种子","选定轮次","TRAIN","TUNE","TEST","证据"],seeds)}</details><p>{link(results,"完整验收表和配对区间")} · {link(ROOT/"PLAN.md","冻结实验计划")} · {link(deployment_path,"部署与开销汇总")}</p>'),
    ]
    toc = ''.join(f'<a href="#{i}">{title}</a>' for i,title,_ in sections)
    content = ''.join(f'<section id="{i}"><h2>{title}</h2>{data}</section>' for i,title,data in sections)
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>修复专家如何分组 · 第23批实验</title>
<style>
:root {{color:#233044;background:#f2f5f8;font:16px/1.7 system-ui,"Noto Sans CJK SC",sans-serif;--accent:#126b65}}
body {{margin:0}} .layout {{display:grid;grid-template-columns:225px minmax(0,1fr);max-width:1500px;margin:auto}}
aside {{position:sticky;top:1.4rem;align-self:start;padding:1rem 1.4rem}} aside a {{display:block;padding:.4rem 0}}
main {{padding:2rem 2.5rem 3rem 0}} header,section {{border:1px solid #d9e2e9;background:#fff;border-radius:12px;padding:1.45rem 1.6rem;margin-bottom:1rem}}
header {{background:#133845;color:white}} h1 {{line-height:1.15;letter-spacing:-.025em;margin:.28rem 0 1rem}}
h2 {{line-height:1.25;margin:.1rem 0 .7rem}} p {{margin:.65rem 0}} a {{color:var(--accent);text-underline-offset:3px}}
.table {{overflow:auto}} table {{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:.7rem 0}}
td,th {{border-bottom:1px solid #e3ebee;padding:.53rem .55rem;text-align:center;white-space:nowrap}}
td:first-child,th:first-child {{text-align:left}} th {{background:#eaf1f5}} tbody tr:hover {{background:#f6faf9}}
details {{padding:.55rem .75rem;background:#f7f9fa;border:1px solid #dbe5e8;border-radius:8px;margin-top:.9rem}}
summary {{cursor:pointer;font-weight:650}} .meta {{font-size:.84rem;letter-spacing:.08em;color:#c0e5e1}} .summary {{font-size:1.06rem}}
@media(max-width:850px) {{.layout {{display:block}} aside {{position:static;padding:.8rem 1rem}} aside a {{display:inline-block;margin-right:.9rem}} main {{padding:0 .8rem 1.5rem}}}}
</style></head><body><div class="layout"><aside><strong>第23批实验</strong>{toc}</aside><main>
<header><div class="meta">RECOGDRIVE · NAVSIM V2 · 单前视</div><h1>修复专家如何分组</h1>
<p class="summary">匹配球面基准的完整 TEST 均值为 <strong>{metrics["score"]:.4f}</strong> ePDMS，提升 <strong>{metrics["delta"]:+.4f}</strong>。本批最高三种子均值为 <strong>{best["means"]["TEST"]["score"]:.4f}</strong>，来自 {escape(best_label)}，{'全平移' if best["design"] == "translation" else '逐簇选算子'}。</p></header>
{content}</main></div></body></html>"""
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("deployment",type=Path)
    p.add_argument("--out",type=Path,default=REPORT)
    a=p.parse_args()
    report(a.results,a.out,a.deployment)
