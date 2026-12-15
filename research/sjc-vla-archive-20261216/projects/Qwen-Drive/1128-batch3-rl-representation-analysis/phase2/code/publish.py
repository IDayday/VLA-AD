"""Integrate the second stage into the batch report."""
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

from trends import GROUPS, METRICS, LAYERS, POSITIONS, OUTPUT, FIRST_WORK, read
from report import DEST, NAMES, link, table, pct
from portable import data_link, embed_figures

WORK = OUTPUT.parent
TASK = WORK.parents[1]
SNAPSHOT = WORK / "phase1-report-source.html"
LABEL = dict(zip(METRICS,("前 1 轴能量","前 5 轴能量","前 10 轴能量","同向率","平均余弦")))


def svg(relative, caption):
    url=quote(os.path.relpath(OUTPUT/"figures"/relative,DEST.parent))
    return f'<figure><a href="{url}"><img src="{url}" loading="lazy" alt="{caption}"></a><figcaption>{caption}</figcaption></figure>'


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def rho_row(name, values):
    return (name,fmt(values["median"]),fmt(values["min"]),fmt(values["max"]),f'{values["defined"]}/{values["total"]}')


def section():
    summary=read(OUTPUT/"trends.json")
    selection=read(OUTPUT/"visual-layer-selection.json")["selected"]
    metrics=summary["correlations"]
    winners=summary["wins"]
    energy_wins=winners["energy5"]
    with np.load(OUTPUT/"trends.npz") as d:
        v=d["values"]
    p=POSITIONS.index(max(POSITIONS,key=lambda x:energy_wins[x]["first_or_tied"]))
    overall=metrics["energy5"]["profile"]
    direction=metrics["mean_cosine"]["profile"]
    e5_winner={"position":NAMES[POSITIONS[p]],"wins":energy_wins[POSITIONS[p]]["first_or_tied"]}
    overview=table(("指标","中位 ρ","最小 ρ","最大 ρ","可比层对"),
                   [rho_row(LABEL[m],metrics[m]["profile"]) for m in METRICS])
    crossgroup=table(("位置固定","指标","跨层中位 ρ","最小 ρ","最大 ρ","可比层对"),
                     [(NAMES[pos],*rho_row(LABEL[m],metrics[m]["by_position"][pos])) for pos in POSITIONS for m in METRICS])
    within=table(("组配对数","指标","跨层中位 ρ","最小 ρ","最大 ρ","可比层对"),
                 [(n,*rho_row(LABEL[m],metrics[m]["by_group"][str(n)])) for n in GROUPS for m in METRICS])
    compare=table(("放宽路径","位置","指标","上升层","下降层","持平层","差值中位","最小差","最大差"),
                  [(f'{x["from"]} → {x["to"]}',NAMES[x["position"]],LABEL[x["metric"]],x["positive"],x["negative"],x["tie"],
                    *(f'{100*x[k]:+.2f}' for k in ("median","min","max"))) for x in summary["contrasts"]])
    layer_tables=[]
    for i,layer in enumerate(LAYERS):
        values=v[i]
        geometry=OUTPUT/f"layer-{layer}"/"geometry.json"
        rows=[]
        for j,g in enumerate(GROUPS):
            for k,pos in enumerate(POSITIONS):
                entry=values[j,k]
                rows.append((g,NAMES[pos],*(pct(e) for e in entry[:4]),fmt(entry[4])))
        directions=" · ".join(link(f"{g} 对全组轴与均值方向",geometry.parent/f"group-{g}.npz") for g in GROUPS)
        layer_tables.append(f'<details><summary>第 {layer} 层 · 32 个完整配置</summary>'+
              table(("场景对","位置",*LABEL.values()),rows)+
              '<p>'+link("完整逐层统计",geometry)+' · '+link("逐场景投影",geometry.parent/"scene-projections.tsv")+'</p>'+
              f'<p>{directions}</p></details>')
    galleries=[]
    for layer,item in selection.items():
        root=OUTPUT/"figures"/f"layer-{layer}"
        gallery=svg(f"layer-{layer}/cohort-156.svg",f"第 {layer} 层，156 对完整样本组。")
        gallery+="".join(f'<details><summary>{n} 对</summary>'+
                         svg(f"layer-{layer}/cohort-{n}.svg",f"第 {layer} 层，{n} 对完整样本组。")+"</details>"
                         for n in reversed(GROUPS[:-1]))
        sensitivity="".join(svg(f"layer-{layer}/sensitivity-{p}.svg",f"第 {layer} 层，{NAMES[p]}的二维嵌入敏感性。") for p in POSITIONS)
        galleries.append(f'<details><summary>第 {layer} 层 · {item["selection"]}</summary>'+
                         f'<p>前两条 PCA 轴保留的配对差分能量中位数为 {pct(item["pca_pair_energy2_median"])}，'
                         f'排序相似度为 {fmt(item["profile_similarity"])}。'
                         +link("二维坐标",root/"embeddings.npz")+' · '+link("参数与解释方差",root/"embedding-config.json")+'</p>'+
                         gallery+f'<details><summary>随机种子与邻域参数复核</summary>{sensitivity}</details></details>')
    winner_rows=[(NAMES[pos],*(f'{winners[m][pos]["first_or_tied"]} / {winners[m][pos]["sole_first"]}' for m in METRICS))
                 for pos in POSITIONS]
    winner_table=table(("位置",*LABEL.values()),winner_rows)
    best_in_full=v[:,-1,p,1]
    group_rho=[metrics["energy5"]["by_position"][pos]["median"] for pos in POSITIONS]
    contrasts=[x for x in summary["contrasts"] if x["metric"]=="energy5"]
    stable=sum(max(x["positive"],x["negative"])==16 for x in contrasts)
    high=max(contrasts,key=lambda x:abs(x["median"]))
    e5_at_depth=v[:,-1,:,1]
    per_depth=np.argmax(e5_at_depth,axis=1)
    peaks=" · ".join(f'{NAMES[pos]}最高的层为 {", ".join(str(LAYERS[i]) for i in np.flatnonzero(per_depth==j))}'
                     for j,pos in enumerate(POSITIONS) if (per_depth==j).any())
    terminals="，".join(f'{NAMES[pos]} {pct(e5_at_depth[0,j])} → {pct(e5_at_depth[-1,j])}'
                         for j,pos in enumerate(POSITIONS))
    sentence_relax=[x for x in contrasts if (x["from"],x["to"]) in ((100,146),(146,156))]
    score_relax=[x for x in contrasts if (x["from"],x["to"]) in ((77,100),(78,105))]
    fixed_sentence_wins=sum(x["positive"]==16 for x in sentence_relax)
    mixed_score=sum(x["positive"]>0 and x["negative"]>0 for x in score_relax)
    agreement_range=f"{pct(v[...,3].min())}–{pct(v[...,3].max())}"
    verified=link("第 31 层回放一致性及覆盖",OUTPUT/"acceptance.json")
    refs=" · ".join([data_link(OUTPUT/"layer-metrics.tsv"),
                     link("所有跨层相关与筛选效应 JSON",OUTPUT/"trends.json"),
                     link("16 层表征数组",OUTPUT/"representations.npz"),
                     link("选层依据",OUTPUT/"visual-layer-selection.json"),verified,link("运行与复核",TASK/"RUN.md")])
    return f"""
<section id="phase2"><h2>第二阶段 · 后半层的共性与变化</h2>
<div class="tiles"><div class="tile"><strong>16</strong><span>零基第 16–31 层</span></div><div class="tile"><strong>512</strong><span>层、位置与样本组配置</span></div><div class="tile"><strong>{fmt(overall["median"])}</strong><span>前 5 轴能量 · 跨层中位 ρ</span></div><div class="tile"><strong>{fmt(direction["median"])}</strong><span>平均余弦 · 跨层中位 ρ</span></div></div>
<p>在每层分别对四位置与八组的 32 个数值排序，然后比较所有 120 对层的排序。前 5 轴能量的排序跨层中位相关为 {fmt(overall["median"])}。{e5_winner["position"]}在 {e5_winner["wins"]}/128 个“层 × 样本组”中并列或独占第一，其 156 对组的前 5 轴能量在 {pct(best_in_full.min())}–{pct(best_in_full.max())} 之间。</p>
<p>在全量 156 对组，{peaks}。第 16 至 31 层的端点变化为 {terminals}。</p>
<p>固定位置后，只比较八个样本组的前 5 轴能量排序，各位置的层间中位 ρ 为 {', '.join(NAMES[pos]+' '+fmt(r) for pos,r in zip(POSITIONS,group_rho))}。五条放宽路径乘四个位置，共 20 项前 5 轴比较，其中 {stable} 项在 16 层均同向。绝对中位变化最大的是 {high["from"]} → {high["to"]} 的{NAMES[high["position"]]}，为 {100*high["median"]:+.2f} 个百分点。</p>
<p>允许增句的两步比较中，{fixed_sentence_wins}/{len(sentence_relax)} 项在所有 16 层的前 5 轴能量均上升。两条只放宽三种子达标要求的路径合计 {len(score_relax)} 项，其中 {mixed_score} 项在不同层有升有降。排序变化同时受纳入场景影响。</p>
<p>同向率落在 {agreement_range}，层间排序的中位相关为 {fmt(metrics["same_way"]["profile"]["median"])}。整体值靠近上限，少数场景的符号变化就会改变名次。平均余弦保留了位移夹角的大小，跨层排序更稳定。</p>
<p>这些是组内统计的层间趋势。相关系数比较同一批配置的相对高低。相同指标可随深度整体升降，配置排序仍可能相似。</p>
{overview}
{svg("layer-rank-correlations.svg","左至右为前 5 轴能量、平均余弦和同向率的层间 Spearman 相关。")}
</section>
<section id="phase2-patterns"><h2>逐层数值与筛选效应</h2>
{svg("depth-trajectories.svg","同句数 100 对与全量 156 对的深度曲线。上排显示前 5 轴能量，下排显示平均余弦。")}
{svg("all-layer-energy.svg","横轴为零基层号，纵轴为样本组对数。各取法按同一指标的共同色标比较。")}
{svg("all-layer-direction.svg","上排为全组同向率，下排为与本组均值差向量的平均余弦。")}
<p>在四个位置间计数，每项为并列或独占第一次数 / 独占第一次数，共 128 个层与组组合。</p>{winner_table}
<details><summary>固定位置时的八组排序</summary>{crossgroup}</details>
<details><summary>固定样本组时的四位置排序</summary>{within}</details>
<details><summary>五条放宽路径的跨层变化</summary><p>能量与同向率差值单位为百分点，平均余弦差值乘 100。组成员可重叠。</p>{compare}</details>
<details><summary>16 层完整配置与数据文件</summary><p>{refs}</p>{''.join(layer_tables)}</details>
</section>
<section id="phase2-visual"><h2>代表层的详细图</h2>
<p>选取最接近多数层统计排序、差异最大，以及 PCA 前两轴保留配对位移最多的三个层作图。每层用 156 对联合拟合坐标，并展示八个完整样本组。第 31 层的全组图见第一阶段。PCA、t-SNE 和 UMAP 用于查看二维结构，方向与能量数值在原始 2560 维空间计算。</p>{''.join(galleries)}
</section>"""


def main():
    from hashlib import sha256
    if not SNAPSHOT.is_file():
        before=DEST.read_bytes()
        receipt=read(FIRST_WORK/"validation.json")
        assert sha256(before).hexdigest()==receipt["sha256"][str(DEST)]
        SNAPSHOT.write_bytes(before)
    original=SNAPSHOT.read_text()
    original=original.replace("Qwen-Drive 第三批第一阶段 · 校正表征","Qwen-Drive 第三批实验 · 校正表征",1)
    original=original.replace("Qwen-Drive · 第三批第一阶段","Qwen-Drive · 第三批实验",1)
    nav='<a href="#phase2">第二阶段 · 后半层</a><a href="#phase2-patterns">跨层筛选效应</a><a href="#phase2-visual">代表层图</a>'
    original=original.replace("</aside>",nav+"</aside>",1)
    original=original.replace("</header>",'<p><a style="color:#fff" href="#phase2">第二阶段 · 16–31 层趋势比较</a></p></header>',1)
    original=original.replace("</main>",section()+"</main>",1)
    original=original.replace("</header>",
        '<p style="font-size:14px">正文、表格和全部图可离线查看。代码、原始向量与复核文件链接指向项目工作区。</p></header>',1)
    original=embed_figures(original,DEST.parent)
    tmp=DEST.with_suffix(".tmp")
    tmp.write_text(original)
    tmp.replace(DEST)
    print(DEST)


if __name__=="__main__":
    main()
