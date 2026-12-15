"""Verify the two accepted rankings and publish the standalone phase-one report."""
from base64 import b64encode
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from html import escape
from html.parser import HTMLParser
from io import BytesIO
from math import isclose
from statistics import median

from prepare import MAIN, METHODS, POPULATION, PROJECT, SEEDS, SIZE, TASK, WORK, atomic, read, write
from batch_contract import sha256

METHOD_LABELS = dict(mean="平均位移", unit="单位方向平均", covariance="协方差对齐",
                     ot="高斯 OT", mlp="残差 MLP")
GROUPS = {
    "65": "近等长组与来自其余日志的双侧稳定对",
    "77": "句数相同且校正后三种子达标",
    "78": "核心动作完整且校正后三种子达标",
    "100": "句数相同",
    "105": "四秒内完成核心动作",
    "114": "校正后三种子达标",
    "146": "句数相同或校正文多一句",
    "156": "全部有效配对",
}
MAIN_FIELDS = {
    "rank": "主种子排名", "scheme": "方案", "benefit": "修复收益",
    "train_delta": "TRAIN ΔPDMS", "train_rescued": "TRAIN 救回 / 407",
    "tune_failure_delta": "TUNE 失败 ΔPDMS", "tune_failure_rescued": "TUNE 救回 / 96",
    "tune_failure_rescued_weighted": "TUNE 加权救回率", "tune_success_delta": "TUNE 成功 ΔPDMS",
    "tune_success_below70": "TUNE 跌破 / 192", "tune_success_below70_weighted": "TUNE 加权跌破率",
    "tune_natural_delta": "TUNE 自然比例净增益", "tune_success_collision_worse": "碰撞分项下降",
    "tune_success_drivable_worse": "可行驶分项下降", "train_A1_delta": "A1 ΔPDMS",
    "train_A2_delta": "A2 ΔPDMS", "train_paired_delta": "有校正文 ΔPDMS",
    "train_other_delta": "其余 ΔPDMS",
}
RECHECK_FIELDS = {
    "rank": "复验排名", "scheme": "方案", "main_rank": "主种子排名",
    "train_delta": "TRAIN ΔPDMS", "train_pdms": "干预 PDMS", "base_pdms": "基线 PDMS",
    "rescued": "救回 / 457", "A1_delta": "A1 ΔPDMS", "A1_rescued": "A1 救回 / 128",
    "A2_delta": "A2 ΔPDMS", "A2_rescued": "A2 救回 / 329", "paired_delta": "有校正文 ΔPDMS",
    "paired_rescued": "有校正文救回 / 156", "other_delta": "其余 ΔPDMS", "other_rescued": "其余救回 / 301",
}


def verify():
    main_receipt = read(WORK/"main/acceptance.json")
    recheck_receipt = read(WORK/"recheck/acceptance.json")
    assert main_receipt == {"status": "accepted", "configurations": 630, "trajectories": 469350, "selected": 16}
    assert recheck_receipt == {"status": "accepted", "configurations": 16, "trajectories": 14624}
    frozen = read(WORK/"frozen.json")
    assert frozen["status"] == "accepted"
    assert (frozen["main_total"], frozen["recheck_total"]) == (469350, 14624)
    for name, digest in frozen["files_sha256"].items():
        assert sha256(TASK/name) == digest, name
    cases = read(WORK/"cases.json")
    assert Counter(row["split"] for row in cases.values()) == {"TRAIN": 457, "TUNE": 288}
    assert Counter(row["stratum"] for row in cases.values() if row["split"] == "TUNE") == dict(enumerate(SIZE))
    assert Counter(row["label"] for row in cases.values() if row["split"] == "TRAIN") == {"A1": 128, "A2": 329}
    assert sum(bool(row.get("paired")) for row in cases.values() if row["split"] == "TRAIN") == 156
    ranks = read(WORK/"ranked.json")
    primary = ranks["results"]
    final = read(WORK/"three-seeds.json")
    assert (ranks["status"], ranks["main_seed"], ranks["scored"]) == ("accepted", MAIN, 469350)
    assert [row["rank"] for row in primary] == list(range(1, 631))
    assert [row["rank"] for row in final] == list(range(1, 17))
    schemes = read(WORK/"schemes.json")
    assert len({row["scheme"] for row in primary}) == 630 and {row["scheme"] for row in primary} == schemes.keys()
    key = lambda r: (-r["benefit"], -r["tune_failure_delta"], -r["tune_failure_rescued_weighted"], r["scheme"])
    assert primary == sorted(primary, key=key)
    top = {row["scheme"]: row["rank"] for row in primary[:16]}
    assert list(top) == ranks["selected"]
    assert len(final) == len({row["scheme"] for row in final}) and {r["scheme"]: r["main_rank"] for r in final} == top
    assert final == sorted(final, key=lambda r: (-r["train_delta"], -r["rescued"], r["scheme"]))
    for r in primary:
        assert isclose(r["benefit"], .6*r["train_delta"] + .4*r["tune_failure_delta"], abs_tol=1e-10)
        assert isclose(r["tune_natural_delta"], (183*r["tune_failure_delta"] + 17292*r["tune_success_delta"])/17475,
                       abs_tol=1e-10)
        assert 0 <= r["train_rescued"] <= 407 and 0 <= r["tune_failure_rescued"] <= 96
        assert 0 <= r["tune_success_below70"] <= 192
    for r in final:
        assert isclose(r["train_delta"], r["train_pdms"] - r["base_pdms"], abs_tol=1e-10)
        assert r["rescued"] == r["A1_rescued"] + r["A2_rescued"] == r["paired_rescued"] + r["other_rescued"]
    for rows, name in ((primary, "main-rank.tsv"), (final, "three-seeds.tsv")):
        with (WORK/name).open(encoding="utf-8") as stream:
            saved = list(csv.DictReader(stream, delimiter="\t"))
        assert saved == [{k: str(v) for k, v in row.items()} for row in rows], name
    return primary, final, schemes, (main_receipt, recheck_receipt)


def table(rows, fields):
    left = {"scheme", "method", "group"}
    header = []
    for field, label in fields.items():
        css = ' class="text"' if field in left else ""
        header.append(f'<th scope="col"{css}>{escape(label)}</th>')
    cells = []
    for row in rows:
        values = []
        for field in fields:
            value = row[field]
            if isinstance(value, float):
                value = f"{value:.2%}" if field.endswith("_weighted") else f"{value:+.2f}" if (
                    field == "benefit" or "delta" in field) else f"{value:.2f}"
            css = ' class="text"' if field in left else ""
            values.append(f"<td{css}>{escape(str(value))}</td>")
        cells.append("<tr>"+"".join(values)+"</tr>")
    return f'<div class="scroll" tabindex="0"><table><thead><tr>{"".join(header)}</tr></thead><tbody>{"".join(cells)}</tbody></table></div>'


def scatter(primary, final, schemes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = dict(mean="Mean shift", unit="Unit-direction shift", covariance="Covariance",
                  ot="Gaussian OT", mlp="MLP")
    colors = ("#236b73", "#6d5fac", "#c15b32", "#396410", "#a53267")
    main_top = {row["scheme"] for row in final}
    fig, ax = plt.subplots(figsize=(10.5, 5.3), layout="constrained")
    ax.axhline(0, color="#91a5a5", lw=.8, zorder=0)
    ax.axvline(0, color="#91a5a5", lw=.8, zorder=0)
    for method, color in zip(METHODS, colors):
        rows = [r for r in primary if schemes[r["scheme"]]["method"] == method]
        ax.scatter([r["tune_success_delta"] for r in rows], [r["benefit"] for r in rows],
                   c=color, s=16, alpha=.56, linewidths=0, label=labels[method])
    selected = [r for r in primary if r["scheme"] in main_top]
    ax.scatter([r["tune_success_delta"] for r in selected], [r["benefit"] for r in selected],
               facecolors="none", edgecolors="#161e25", s=60, lw=.8, label="Top 16")
    ax.set(xlabel="TUNE baseline-success ΔPDMS (points)", ylabel="Selection score (points)")
    ax.legend(frameon=False, ncols=3, loc="best")
    ax.spines[["top","right"]].set_visible(False)
    with BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=155)
        image = b64encode(buffer.getvalue()).decode("ascii")
    plt.close(fig)
    return (f'<figure><img src="data:image/png;base64,{image}" '
            'alt="横轴为 TUNE 原成功场景的 PDMS 变化，纵轴为主种子修复收益，黑圈标示前 16 个方案">'
            '<figcaption>每个点对应同一组 745 个评价场景上的一个方案。横轴使用 TUNE 原成功组的分层加权均值，'
            '纵轴使用主种子选型分。黑圈标记进入 TRAIN 三种子复验的 16 组。</figcaption></figure>')


def download(name):
    data = b64encode((WORK/name).read_bytes()).decode("ascii")
    return f'<a href="data:text/tab-separated-values;base64,{data}" download="{name}">{name}</a>'


def full_evaluation_section():
    rollup_path = WORK/"full/rollup.json"
    if not rollup_path.exists():
        return "", ""
    full = read(rollup_path)
    if not full["results"]:
        return "", ""
    assert full["seed"] == MAIN
    assert full["summary_sha256"] == sha256(WORK/"full/summary.tsv")
    fields = {"rank":"复验名次", "scheme":"方案", "split":"划分", "scenes":"场景数",
              "baseline":"基线 PDMS", "pdms":"干预 PDMS", "delta":"ΔPDMS",
              "failure_delta":"原失败组 ΔPDMS", "rescues":"救回数", "baseline_failures":"原失败组场景数",
              "success_delta":"原成功组 ΔPDMS", "drops_below_70":"跌破 70 数", "baseline_successes":"原成功组场景数",
              "collision_delta":"责任碰撞分项变化", "drivable_delta":"可行驶分项变化"}
    rows = []
    times = []
    beijing = timezone(timedelta(hours=8))
    for item in full["results"]:
        assert item["status"] == "accepted" and item["seed"] == MAIN
        assert {k:v["scenes"] for k,v in item["splits"].items()} == {"TEST":12146, "TRAIN":85813}
        started = datetime.fromisoformat(item["started_utc"])
        finished = datetime.fromisoformat(item["finished_utc"])
        assert started < datetime.fromisoformat(full["cutoff_utc"]) and started < finished
        times.append({"rank":item["rank"], "scheme":item["scheme"],
                      "started":started.astimezone(beijing).strftime("%m-%d %H:%M:%S"),
                      "finished":finished.astimezone(beijing).strftime("%m-%d %H:%M:%S")})
        for split, values in item["splits"].items():
            rows.append({"rank":item["rank"], "scheme":item["scheme"], "split":split, **values,
                         "collision_delta":values["metric_deltas"]["no_at_fault_collisions"],
                         "drivable_delta":values["metric_deltas"]["drivable_area_compliance"]})
    best_test = max((r for r in rows if r["split"] == "TEST"), key=lambda r:r["pdms"])
    status = "已验收" if full["status"] == "accepted" else "截至本报告已验收"
    section = f'''<section id="full-evaluation"><h2>完整 TEST 与 TRAIN · 主种子</h2>
    <p>{status} {full["schemes_completed"]} 个方案，共 {full["trajectories"]:,} 条新评分轨迹。按 TRAIN 三种子复验名次依次启动。
    各方案使用种子 {MAIN}，完整覆盖 NAVSIM v1.1 TEST 的 12,146 个场景与 TRAIN 的 85,813 个场景。
    11 月 29 日北京时间 13:00 停止启动新方案，当时在跑的方案评完两个划分。</p>
    <p>已完成方案中 TEST PDMS 最高的是 <code>{escape(best_test["scheme"])}</code>。
    TEST PDMS 为 {best_test["pdms"]:.2f}，同种子基线为 {best_test["baseline"]:.2f}，配对变化 {best_test["delta"]:+.2f} 分。</p>
    {table(rows, fields)}
    <p>原失败和原成功按各场景主种子基线是否达到 70 区分。救回和跌破 70 是同场景跨过阈值的原始数量。</p>
    <details><summary>各方案启动与验收时间（北京时间）</summary>
    {table(times, {"rank":"复验名次","scheme":"方案","started":"实际启动","finished":"验收"})}</details></section>'''
    return '<a href="#full-evaluation">完整 TEST 与 TRAIN</a>', section


def report(primary, final, schemes, receipts, path):
    best = primary[0]
    replicated = final[0]
    main_by_id = {r["scheme"]:r for r in primary}
    paired = main_by_id[replicated["scheme"]]
    net = max(primary, key=lambda r: r["tune_natural_delta"])
    improve = sum(r["benefit"] > 0 for r in primary)
    both = sum(r["benefit"] > 0 and r["tune_success_delta"] >= 0 for r in primary)
    methods = []
    for method in METHODS:
        rows = [r for r in primary if schemes[r["scheme"]]["method"] == method]
        methods.append({"method": METHOD_LABELS[method], "count": len(rows),
                        "median": median(r["benefit"] for r in rows), "benefit": rows[0]["benefit"],
                        "scheme": rows[0]["scheme"], "tune_success_delta": rows[0]["tune_success_delta"],
                        "selected": sum(schemes[r["scheme"]]["method"] == method for r in final)})
    groups = [{"count": i, "group": label, "ranks": "32、64" if int(i) < 100 else "32、64、96"}
              for i, label in GROUPS.items()]
    full_navigation, full_section = full_evaluation_section()
    overview = f"""
    <section id="findings"><h2>主要结果</h2>
    <p>主种子首名 <code>{escape(best["scheme"])}</code> 的修复收益为 <b>{best["benefit"]:+.2f}</b> 分。
    TRAIN 平均 ΔPDMS 为 <b>{best["train_delta"]:+.2f}</b> 分，TUNE 原失败组加权 ΔPDMS 为
    <b>{best["tune_failure_delta"]:+.2f}</b> 分。TUNE 原成功组的加权变化为 <b>{best["tune_success_delta"]:+.2f}</b> 分，
    其中 {best["tune_success_below70"]} / 192 降至 70 分以下。</p>
    <p>TRAIN 三种子首名 <code>{escape(replicated["scheme"])}</code> 在主种子排第 {replicated["main_rank"]}。
    在 457 个 TRAIN A 类场景上，三种子平均 PDMS 为 {replicated["train_pdms"]:.2f}，同噪声基线为
    {replicated["base_pdms"]:.2f}，提升 <b>{replicated["train_delta"]:+.2f}</b> 分，救回 <b>{replicated["rescued"]} / 457</b>。
    该方案在 TUNE 主种子上的原失败组与原成功组分别变化 {paired["tune_failure_delta"]:+.2f} 和
    {paired["tune_success_delta"]:+.2f} 分。</p>
    <p>630 个方案中，{improve} 个修复收益为正，其中 {both} 个的 TUNE 原成功组均分持平或提升。
    按 TUNE 的自然成功与失败比例看，估计净增益最高的方案是 <code>{escape(net["scheme"])}</code>
    （{net["tune_natural_delta"]:+.2f} 分）。TUNE 样本同时参与选型。</p></section>"""
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>Qwen-Drive · 第四批表征干预</title>
<style>
:root{{color-scheme:light;--ink:#173331;--muted:#486460;--line:#cedeD9;--accent:#236b73;--bg:#f3f7f5}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,sans-serif}}
a{{color:var(--accent)}} nav{{position:fixed;inset:0 auto 0 0;width:13.5rem;padding:2.2rem 1.3rem;background:#143f41;color:white}}
nav a{{display:block;color:#ddf1e9;margin:.9rem 0}} main{{margin-left:13.5rem;padding:2rem clamp(1rem,3.5vw,4rem);max-width:120rem}}
header,section{{background:white;border:1px solid var(--line);border-radius:.65rem;padding:1.3rem 1.6rem;margin-bottom:1rem}}
header{{background:#1d5758;color:white}} h1,h2,h3,p{{margin:.35em 0 .65em}} h1{{line-height:1.2;font-size:clamp(1.75rem,3vw,2.6rem)}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;min-width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #e0ebe7;padding:.38rem .68rem;text-align:center}}
th{{background:#e9f2ee}} .text{{text-align:left}} tr:nth-child(even) td{{background:#f6f9f8}} figure{{margin:0;max-width:65rem}}
img{{display:block;width:100%;height:auto}} figcaption{{color:var(--muted);margin:.6rem 0 1.2rem}}
summary{{cursor:pointer;font-weight:600;margin:.7em 0}} code{{overflow-wrap:anywhere}} pre{{white-space:pre-wrap}}
@media(max-width:800px){{nav{{position:static;width:auto;padding:1rem}} nav a{{display:inline-block;margin:.15rem .6rem .15rem 0}} main{{margin:0;padding:.75rem}}}}
</style></head><body>
<nav aria-label="目录"><b>Qwen-Drive 第四批</b><a href="#findings">主要结果</a><a href="#main">主种子收益与损伤</a>
<a href="#recheck">TRAIN 三种子复验</a>{full_navigation}<a href="#method">方法与复核</a></nav><main>
<header><h1>自由生成中的驾驶表征干预</h1><p>第一阶段 · NAVSIM v1.1 · Qwen-Drive-1.0-4B / planner-rl</p>
<p>630 个主种子方案 · 16 个 TRAIN 三种子复验 · {sum(r["trajectories"] for r in receipts):,} 条新评分轨迹</p></header>
{overview}
<section id="main"><h2>主种子收益与损伤</h2>{scatter(primary, final, schemes)}
<p>五种映射的中位数按各自的全部配置汇总。下表的 TUNE 成功变化与每种映射的修复收益首名对应。</p>
{table(methods, {"method":"映射","count":"方案数","median":"修复收益中位数","benefit":"最高修复收益",
                 "scheme":"对应方案","tune_success_delta":"TUNE 成功 ΔPDMS","selected":"进入复验"})}
<details><summary>展开 630 个方案的完整排序</summary>{table(primary,MAIN_FIELDS)}</details>
<p>下载完整榜单 {download("main-rank.tsv")}</p></section>
<section id="recheck"><h2>TRAIN 三种子复验</h2>
<p>16 个方案由主种子修复收益排序冻结。表中按每场景三种子配对 ΔPDMS 的平均值排序。干预后三种子均分达到 70 且至少两个种子各自达到 70 时计为救回。</p>
{table(final,RECHECK_FIELDS)}<p>下载复验表 {download("three-seeds.tsv")}</p></section>
{full_section}
<section id="method"><h2>方法与复核</h2>
<details open><summary>样本、种子与排序</summary>
<p>TRAIN 457 个 A 类场景的基线三种子平均 PDMS 均低于 70。主种子上 407 个低于 70，
50 个已达标。TUNE 从与 TRAIN 日志相斥的 17,475 个原始场景中按基线 PDMS 分层抽 288 个。
每层用总体场景数与样本数的比值加权。主种子为 {MAIN}，复验种子为 {SEEDS[0]} 和 {SEEDS[2]}。</p>
{table([{"band": n, "population": p, "size": s} for n,p,s in zip(("0","(0, 50)","[50, 70)","[70, 80)","[80, 90)","[90, 100)","100"),POPULATION,SIZE)],
       {"band":"原始 PDMS 档位","population":"总体","size":"抽样数"})}
<p>以百分制报告 ΔPDMS。修复收益是 0.60 × TRAIN 平均 ΔPDMS 加 0.40 × TUNE 原失败组加权 ΔPDMS。
TUNE 自然比例净增益给原失败和原成功组的权重分别为 183 / 17,475 和 17,292 / 17,475。
TUNE 原成功组分项下降和跌破 70 的计数用抽样场景直接计算。</p></details>
<details><summary>配置与干预位置</summary>
{table(groups,{"count":"拟合场景对","group":"拟合组定义","ranks":"子空间维度"})}
<p>每组在句号和 assistant 结束符分别拟合。每层用未中心化的配对差分 SVD 构建干预基。冻结模型权重，对零基
16–31 层在整段自由生成中应用子空间映射，正文第一个 token 的预测状态起生效。映射包括平均位移、单位方向平均、
协方差对齐、高斯最优传输和残差 MLP。力度为固定 1、固定 1.5、似然门控。方案标识依次为拟合对数、位置、维度、映射、力度，
其中 <code>end</code> 为结束符，<code>period</code> 为句号。</p></details>
<details><summary>验收与原始检查点</summary>
<p>主种子覆盖 630 × 745 = 469,350 条，复验覆盖 16 × 457 × 2 = 14,624 条。两个阶段在同场景、同动作噪声下与原生基线比较。
早期固定 1.5 倍协方差方案的位移范数在 FP32 下溢出计算范围，续跑仅在生成之后使用 FP64 重算溢出的范数。
项目内复核入口为 <code>{escape(TASK.name)}/RUN.md</code>。冻结配置、样本和各组参数的文件摘要保存在
<code>work/frozen.json</code>，按场景与方案分片保存生成和得分，原始回执为
<code>work/main/acceptance.json</code> 与 <code>work/recheck/acceptance.json</code>。</p></details>
</section></main></body></html>"""
    with atomic(path) as tmp:
        tmp.write_text(html, encoding="utf-8")


class OfflineAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.figures = 0
        self.tables = set()

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "img":
            assert attrs["src"].startswith("data:image/png;base64,")
            self.figures += 1
        if tag == "a":
            url = attrs["href"]
            if url.startswith("data:text/tab-separated-values;base64,"):
                name = attrs["download"]
                encoded = b64encode((WORK/name).read_bytes()).decode("ascii")
                assert url.split(",", 1)[1] == encoded, name
                self.tables.add(name)
            else:
                assert url.startswith("#"), url


def update_navigation(primary, final):
    nav = PROJECT/"doc/研究导航.md"
    content = nav.read_text(encoding="utf-8")
    prefix = f"| [第4批 RL 驾驶表征干预](../{TASK.name}/PLAN.md)"
    lines = content.splitlines()
    full_path = WORK/"full/rollup.json"
    full = read(full_path) if full_path.exists() else None
    if full and full["status"] == "accepted" and full["schemes_completed"]:
        supplement = f" · [完整 TEST 与 TRAIN](work-output/{TASK.name}/index.html#full-evaluation)"
    else:
        supplement = ""
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            if supplement and supplement not in line:
                lines[index] = line.rstrip().removesuffix("|").rstrip()+supplement+" |"
                with atomic(nav) as tmp:
                    tmp.write_text("\n".join(lines)+"\n", encoding="utf-8")
            return
    row = (f"{prefix} | NAVSIM v1.1 上完整评价 630 个全程干预方案。主种子首名修复收益为 "
           f"{primary['benefit']:+.2f} 分，TRAIN 三种子复验最高提升 {final['train_delta']:+.2f} 分，"
           f"救回 {final['rescued']} / 457 个 A 类场景。 | [正式报告](work-output/{TASK.name}/index.html){supplement} |")
    with atomic(nav) as tmp:
        tmp.write_text(content.rstrip()+"\n"+row+"\n", encoding="utf-8")


def main():
    primary, final, schemes, receipts = verify()
    path = PROJECT/"doc/work-output"/TASK.name/"index.html"
    report(primary, final, schemes, receipts, path)
    assets = OfflineAssets()
    assets.feed(path.read_text(encoding="utf-8"))
    assert assets.figures == 1 and assets.tables == {"main-rank.tsv", "three-seeds.tsv"}
    update_navigation(primary[0], final[0])
    receipt = {"status":"accepted", "html":str(path.relative_to(PROJECT)),
               "sha256":sha256(path), "figures":assets.figures, "embedded_tables":sorted(assets.tables)}
    full_path = WORK/"full/rollup.json"
    if full_path.exists() and (full:=read(full_path))["results"]:
        assert 'id="full-evaluation"' in path.read_text(encoding="utf-8")
        receipt["full_evaluation"]={k:full[k] for k in ("status","schemes_completed","trajectories","summary_sha256")}
    write(WORK/"report-acceptance.json",receipt)
    print(path)


if __name__ == "__main__":
    main()
