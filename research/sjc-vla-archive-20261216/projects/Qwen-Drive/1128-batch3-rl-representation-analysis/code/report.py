"""Publish phase-one results from validated full-cohort statistics."""
from html import escape
from statistics import median
from urllib.parse import quote
import os

import numpy as np

from analyze import STATS
from prepare import PROJECT, TASK, WORK, POSITIONS, read

DEST = PROJECT / "doc/work-output" / TASK.name / "index.html"
NAMES = dict(zip(POSITIONS, ("正文均值","正文句号","assistant 结束符","结束换行")))
CRITERIA = dict(zip(("65","77","78","100","105","114","146","156"), (
    "近等长与双侧三种子稳定样本并集","同句数且三种子达标","动作完整且三种子达标",
    "同句数","四秒内动作完整","校正后三种子达标","至多增加一句","全部有效配对")))


def pct(value):
    return f"{value:.1%}"


def link(label, path):
    return f'<a href="{quote(os.path.relpath(path, DEST.parent))}">{escape(label)}</a>'


def table(headers, rows):
    titles = "".join(f"<th>{h}</th>" for h in headers)
    cells = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{titles}</tr></thead><tbody>{cells}</tbody></table></div>'


def figure(name, caption, eager=False):
    url = quote(os.path.relpath(STATS / "figures" / f"{name}.svg", DEST.parent))
    loading = "eager" if eager else "lazy"
    return f'<figure><a href="{url}"><img src="{url}" loading="{loading}" alt="{escape(caption)}"></a><figcaption>{escape(caption)}</figcaption></figure>'


def range_text(values, format=pct):
    return f"{format(min(values))}–{format(max(values))}"


def build():
    geometry = read(STATS / "geometry.json")
    manifest = read(WORK / "manifest.json")
    gate = read(WORK / "gate/acceptance.json")
    capture = read(WORK / "formal/acceptance.json")
    assert set(geometry) == set(CRITERIA) and capture["pairs"] == 156 and capture["controls"] == 16
    sites = geometry["156"]["sites"]
    maxima = max(POSITIONS, key=lambda p: sites[p]["full"]["cumulative"][4])
    combined = [(n,p,s) for n,g in geometry.items() for p,s in g["sites"].items()]
    lines = []
    reference = []
    by_failure = []
    for n,p,s in combined:
        full, cv = s["full"], s["log_reference"]
        e = full["cumulative"]
        lines.append((n,NAMES[p],pct(e[0]),pct(e[4]),pct(e[9]),pct(full["same_way"]),f'{full["mean_cosine"]:.3f}'))
        reference.append((n,NAMES[p],pct(cv["energy5"]),range_text(cv["ci95"]["energy5"]),
                          pct(cv["same_way"]),range_text(cv["ci95"]["same_way"]),
                          f'{cv["mean_cosine"]:.3f}',range_text(cv["permutation"]["ci95"]),
                          f'{cv["permutation"]["p_one_sided"]:.3f}'))
        a1,a2 = (full["by_failure"][a] for a in ("A1","A2"))
        by_failure.append((n,NAMES[p],pct(a1["same_way"]),pct(a2["same_way"]),
                           f'{a1["mean_cosine"]:.3f}',f'{a2["mean_cosine"]:.3f}',
                           f'{full["length_cosine_spearman"]:+.3f}'))
    size_rows, angle_rows, controls = [], [], []
    for n,g in geometry.items():
        for i,p in enumerate(POSITIONS):
            if sample := g["sites"][p]["size65_cumulative_quantiles"]:
                size_rows.append((n,NAMES[p],pct(sample[1][4]),range_text([sample[0][4],sample[2][4]])))
            for j in range(i+1,4):
                q = POSITIONS[j]
                a = g["angles_deg"][i][j]
                angle_rows.append((n,NAMES[p],NAMES[q],pct(g["transfer"][i][j]),pct(g["transfer"][j][i]),
                                   pct(g["transfer_log_reference"][i][j]),pct(g["transfer_log_reference"][j][i]),
                                   " / ".join(f"{x:.1f}°" for x in reversed(a))))
            comparison = list(g["sites"][p]["control"].values())
            control_cos, target_cos = zip(*(x["cosine"] for x in comparison))
            controls.append((n,NAMES[p],len(comparison),f"{median(control_cos):.3f}",
                             f"{median(target_cos):.3f}",f"{median(x['norm'][0] for x in comparison):.2f}",
                             f"{median(x['norm'][1] for x in comparison):.2f}",
                             pct(np.mean(np.array(target_cos)>np.array(control_cos)))))
    group_rows = []
    for n, group in manifest["groups"].items():
        a = [manifest["rows"][t] for t in group]
        a1 = sum(r["failure_class"] == "A1" for r in a)
        group_rows.append((n,CRITERIA[n],geometry[n]["logs"],a1,len(a)-a1))

    all_pct = range_text([x["full"]["cumulative"][4] for x in sites.values()])
    all_cos = range_text([x["full"]["mean_cosine"] for x in sites.values()],lambda x:f"{x:.3f}")
    all_dir = range_text([x["full"]["same_way"] for x in sites.values()])
    sentence = f'全量组中，前 5 轴累计能量为 {all_pct}，以{NAMES[maxima]}最高。四种取法的组内同向率为 {all_dir}，平均余弦为 {all_cos}。'
    best = sites[maxima]["full"]
    text_spectral = (f'在全量组能量最高的{NAMES[maxima]}位置，前 1、5、10 轴分别解释'
                     f'{pct(best["cumulative"][0])}、{pct(best["cumulative"][4])}、{pct(best["cumulative"][9])}的差分能量。')
    best_count = sum(max(g["sites"], key=lambda p: g["sites"][p]["full"]["cumulative"][4]) == maxima
                     for g in geometry.values())
    e5 = [g["sites"][maxima]["full"]["cumulative"][4] for g in geometry.values()]
    transfer = np.array(geometry["156"]["transfer"])
    cross_max = transfer[~np.eye(4, dtype=bool)].max()
    rho = [s["full"]["length_cosine_spearman"] for s in sites.values()]
    rho_range = range_text(rho, lambda x: f"{x:.2f}")
    target_ahead = [sum(x["cosine"][1] > x["cosine"][0] for x in s["control"].values())
                    for s in sites.values()]
    nav = [("result","主要结果"),("spectra","差分能量与方向"),("transfer","跨位置结构"),("embedding","二维可视化"),
           ("cohorts","样本口径"),("appendix","诊断与复核")]
    nav_html = "".join(f'<a href="#{key}">{name}</a>' for key,name in nav)
    geometry_links = " · ".join(link(f"{n} 对",STATS / f"group-{n}.npz") for n in geometry)
    group_gallery = "".join(f'<details {"open" if n=="156" else ""}><summary>{n} 对 · {CRITERIA[n]}</summary>'
                            + figure(f"cohort-{n}",f"{n} 对全部高亮。四列分别对应四个取法，浅灰为该口径之外的场景。")
                            + "</details>" for n in reversed(geometry))
    parameter_gallery = "".join(figure(f"sensitivity-{p}",f"{NAMES[p]}。156 对的两个邻域参数和两个随机种子。")
                                for p in POSITIONS)
    sources = [
        ("实验 PLAN", TASK/"PLAN.md"),("冻结场景及重放清单",WORK/"manifest.json"),("DSW 回执", WORK/"dsw/acceptance.json"),
        ("DLC 16 卡一致性回执",WORK/"gate/acceptance.json"),("DLC 正式采集回执",WORK/"formal/acceptance.json"),
        ("原文、校正文表征数组",STATS/"representations.npz"),("逐场景投影 TSV",STATS/"scene-projections.tsv"),
        ("全部数值 JSON",STATS/"geometry.json"),("二维坐标",STATS/"embeddings.npz"),("绘图配置",STATS/"embedding-config.json"),
        ("统计代码",TASK/"code/analyze.py"),("绘图代码",TASK/"code/figures.py"),("采集代码",TASK/"code/capture.py"),
        ("运行与复核",TASK/"RUN.md"),("计算池监控记录",WORK/"pool-watch.log"),
        ("第二批正式报告",PROJECT/"doc/work-output/1127-batch2-rl-v1-text-correction/index.html")]
    refs = "".join(f'<li>{link(label,path)}</li>' for label,path in sources)
    contents = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen-Drive 第三批第一阶段 · 校正表征</title>
<style>
:root{{--ink:#192e39;--muted:#526773;--accent:#176b72;--line:#d9e4e7;--canvas:#f6f8f7;--paper:#fff}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--canvas);color:var(--ink);font:16px/1.62 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",sans-serif}}
aside{{position:fixed;left:0;top:0;bottom:0;width:214px;padding:36px 21px;background:#102f38;color:#e1f1ee}}aside b{{display:block;margin-bottom:21px}}aside a{{display:block;padding:8px;color:#d7edeb;text-decoration:none;border-radius:6px}}aside a:hover{{background:#24505a}}
main{{margin-left:214px;padding:36px 4vw 80px;max-width:1500px}}header{{padding:38px 32px;color:#f1fbf9;background:linear-gradient(115deg,#153c49,#246c6e);border-radius:19px}}h1{{font-size:clamp(26px,4vw,43px);line-height:1.2;margin:8px 0 16px}}h2{{margin-top:0;font-size:24px}}h3{{font-size:17px}}header p{{margin-bottom:0;max-width:880px}}
section{{margin-top:24px;padding:25px;background:var(--paper);border:1px solid var(--line);border-radius:15px;scroll-margin-top:16px}}.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:14px 0}}.tile{{padding:14px 16px;background:#e9f4f1;border-radius:10px}}.tile strong{{display:block;font-size:26px;color:#145359}}.tile span{{font-size:13px;color:var(--muted)}}
a{{color:var(--accent)}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{text-align:center;padding:7px 10px;border-bottom:1px solid var(--line);white-space:nowrap}}th{{background:#eaf2f1}}td:nth-child(2),th:nth-child(2){{text-align:left}}tr:nth-child(even){{background:#f9fbfb}}
figure{{margin:18px 0}}img{{width:100%;height:auto;border:1px solid var(--line);border-radius:9px;background:#fff}}figcaption,.muted{{font-size:14px;color:var(--muted)}}details{{margin:12px 0;padding:10px 13px;border:1px solid var(--line);border-radius:8px}}summary{{font-weight:650;color:#145359;cursor:pointer}}.links{{columns:2}}
@media(max-width:820px){{aside{{position:static;width:auto;padding:12px}}aside b{{margin:0}}aside a{{display:inline-block;padding:5px}}main{{margin:0;padding:17px}}section,header{{padding:16px}}.links{{columns:1}}}}
</style>
<aside><b>Qwen-Drive · 第三批第一阶段</b>{nav_html}</aside>
<main>
<header><div>NAVSIM v1.1 TRAIN · Qwen-Drive-1.0-4B planner-rl</div><h1>有效驾驶文本校正的表征变化</h1><p>{sentence}</p></header>
<section id="result"><h2>主要结果</h2>
<div class="tiles"><div class="tile"><strong>156</strong><span>配对场景</span></div><div class="tile"><strong>111</strong><span>独立驾驶日志</span></div><div class="tile"><strong>32</strong><span>样本口径与取法组合</span></div><div class="tile"><strong>{pct(best["cumulative"][4])}</strong><span>全量组最高前 5 轴能量</span></div></div>
<p>{text_spectral} {NAMES[maxima]}在 {best_count} 个样本组的前 5 轴能量最高，各组为 {range_text(e5)}。这说明差分具有集中结构，同时包含分布在更多轴上的变化。</p>
<p>四个取法都存在普遍同向的位移。全量组中，token 长度变化与投影余弦的 Spearman 相关为 {rho_range}。在 16 个诊断场景里，目标稿余弦大于同义稿的场景数因取法而异，为 {min(target_ahead)}–{max(target_ahead)} 个。文本长度和措辞都可能影响这一方向。驾驶干预效果需要由后续实验测量。</p>
<p>同一场景的原文和校正文各按归档 token 重放一次。取语言主干最后一个 block 的 2560 维残差输出，覆盖正文均值、正文句号、assistant 结束符及结束换行。每组使用全部成员求方向与子空间。</p></section>
<section id="spectra"><h2>差分能量与共同方向</h2>
{figure("spectra","未中心化 SVD。上排是单轴差分能量，下排是累计差分能量。",True)}
<p>差分由校正向量减原文向量。能量是差分矩阵的奇异值平方。同向率为差分在全组均值方向上投影为正的比例，平均余弦衡量与该方向的角度。</p>
{table(("配对","取法","前 1 轴","前 5 轴","前 10 轴","同向率","平均余弦"),lines)}</section>
<section id="transfer"><h2>四个位置的差分结构</h2>
{figure("transfer","横轴为被解释的位置，纵轴为拟合前 5 轴的位置。对角线上是该位置自身的前 5 轴能量。",True)}
<p>矩阵的每一格使用该组完整样本。全量组四个位置各自的能量明显集中，跨位置解释率最高为 {pct(cross_max)}。即使同一段文字末尾的三个相邻位置，也呈现不同的主差分轴。</p></section>
<section id="embedding"><h2>PCA、t-SNE 与 UMAP</h2>
<p>每个位置对全部 156 对拟合统一坐标。PCA 箭头从原文指向校正文。差分 PCA 先去掉平均位移，再按 A1/A2 着色。t-SNE 和 UMAP 展示局部变化，图形以固定参数和重复随机种子互相核对。</p>{group_gallery}
<details><summary>t-SNE 与 UMAP 参数复核</summary>{parameter_gallery}</details></section>
<section id="cohorts"><h2>八个完整样本组</h2>
{table(("配对","筛选","日志","A1","A2"),group_rows)}<p>按场景去重。原文失分和校正后的动作标签来自第二批的三个动作种子。样本组有重叠。</p></section>
<section id="appendix"><h2>诊断与复核</h2>
<details><summary>各组内部逐日志留一参考</summary><p>每次留出同一组的一段驾驶日志，最终统计覆盖组内全部场景。全量组{NAMES[maxima]}的前 5 轴留出能量为 {pct(sites[maxima]["log_reference"]["energy5"])}。区间按日志聚类重抽样，置换在日志级翻转校正文与原文的配对符号。</p>
{table(("配对","取法","前 5 轴","95% 区间","同向率","95% 区间","平均余弦","置换 95%","单侧 p"),reference)}</details>
<details><summary>A1/A2 和正文 token 数变化</summary>
{table(("配对","取法","A1 同向","A2 同向","A1 余弦","A2 余弦","长度差与余弦 Spearman"),by_failure)}</details>
<details><summary>四位置交叉投影和五维子空间主角度</summary>
{table(("配对","位置 A","位置 B","A → B","B → A","A → B 日志参考","B → A 日志参考","主角度（小到大）"),angle_rows)}</details>
<details><summary>抽取 65 对的谱敏感性</summary><p>每组按 A1/A2 比例重复无放回抽取 200 次。这些结果供比较样本量对谱形的影响。</p>
{table(("原组配对","取法","前 5 轴能量中位数","95% 抽样区间"),size_rows)}</details>
<details><summary>第二批同义改写对照</summary><p>16 个已有诊断场景的同义改写和单因素目标稿均使用实际留存的文本。投影方向使用与对应诊断日志分离的拟合样本。表内余弦及范数取中位数，最后一列为目标稿余弦大于同义稿的比例。诊断目标稿的动作验收口径见第二批报告。</p>
{table(("配对","取法","诊断数","同义余弦","目标余弦","同义范数","目标范数","目标余弦较大"),controls)}</details>
<details open><summary>源文件与可复算产物</summary>
<p>DSW 两对样本与 DLC 16 卡的观测值逐元素一致，最大绝对差 {max(gate["max_abs_errors"]):g}。主分析覆盖 1,248 个向量，额外复用 16 个诊断场景。</p>
<p>各组全量拟合的前 10 轴与校正均值方向见 {geometry_links}。</p><ul class="links">{refs}</ul></details>
</section>
</main></html>"""
    DEST.parent.mkdir(parents=True, exist_ok=True)
    temporary = DEST.with_suffix(".tmp")
    temporary.write_text(contents)
    temporary.replace(DEST)
    print(DEST)


if __name__ == "__main__":
    build()
