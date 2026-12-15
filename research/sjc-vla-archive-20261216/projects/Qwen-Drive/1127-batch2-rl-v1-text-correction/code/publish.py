"""Publish the paired replay index and the second-batch HTML report."""
from collections import Counter
from html import escape
import os
import re
from statistics import median

from common import MAIN_SEED, SEEDS, TASK, WORK, atomic, case_for, original, read, write
from pipeline import assess
from status import audit

PROJECT = TASK.parent
REPORT = PROJECT / "doc/work-output/1127-batch2-rl-v1-text-correction/index.html"


def turn_positions(record):
    close = record["turn_ending_token_ids"]
    last = record["last_valid_token_index"]
    content_end = last - len(close)
    return {"content_end": content_end, "assistant_end": content_end + 1, "closing_newline_end": last}


def text_shape(record):
    text = record["reasoning"].strip()
    return {
        "reasoning": text,
        "sentences": len([part for part in re.split(r"(?<=[.!?])\s+|[。！？]+", text) if part.strip()]),
        "words": len(re.findall(r"\b\w+(?:[-'’]\w+)*\b", text)),
        "assistant_content_tokens": len(record["closed_assistant_token_ids"]) - len(record["turn_ending_token_ids"]),
    }


def pair(row):
    token, attempt = row["token"], row["selected_attempt"]
    case = case_for(token)
    directory = WORK / "requests" / token / str(attempt)
    receipt = read(directory / "decision.json")
    assert receipt["status"] == "accepted" and set(receipt["seeds"]) == set(SEEDS)
    request = read(directory / "request.json")
    assert request["token"] == token
    tokenized, style = None, None
    source, corrected = {}, {}
    scores, checks = {}, {}
    for seed in SEEDS:
        run = original(case, seed)
        prediction = directory / f"{seed}.inference.json"
        score_path = directory / f"{seed}.score.json"
        observed = read(prediction)
        assert observed["assistant_text"] == request["text"]
        assert all(observed[k] == run[k] for k in ("processed_input_sha256", "expert_noise_sha256",
                                                  "turn_ending_token_ids"))
        ids = observed["closed_assistant_token_ids"]
        if tokenized is None:
            tokenized = ids
        assert ids == tokenized and observed["source_sample_id"] == run["sample_id"]
        if seed == MAIN_SEED:
            style = {"original": text_shape(run), "corrected": text_shape(observed)}
        scores[seed] = read(score_path)["metrics"]
        checks[seed] = assess(case["scores"][str(seed)], scores[seed])
        source[str(seed)] = {**case["predictions"][str(seed)], "turn_positions": turn_positions(run)}
        corrected[str(seed)] = {"inference": str(prediction.relative_to(TASK)),
                                "score": str(score_path.relative_to(TASK)), "turn_positions": turn_positions(observed)}
    assert checks[MAIN_SEED]["pass"] and any(checks[seed]["pass"] for seed in SEEDS if seed != MAIN_SEED)
    assert all(check["safe"] for check in checks.values())
    average = sum(scores[seed]["score"] for seed in receipt["seeds"]) / len(SEEDS)
    assert average == receipt["mean_pdms"] and average > 0
    return {"token": token, "label": row["label"], "model": "rl", "split": "TRAIN", "main_seed": MAIN_SEED,
            "seeds": SEEDS, "baseline": source, "corrected": corrected, "mean_pdms": average,
            "review": f"work/{row['review_path']}", "case": f"work/cases/{token}.json",
            "attempt": str(attempt), "text_shape": style}


def link(path, title):
    href = os.path.relpath(path, REPORT.parent)
    return f'<a href="{escape(href, quote=True)}">{escape(title)}</a>'


def table(headers, rows):
    html_rows = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return "<table><thead><tr>" + "".join(f"<th>{item}</th>" for item in headers) + "</tr></thead><tbody>" + html_rows + "</tbody></table>"


def render(result, pairs, review_stats, spot):
    stage2_path = TASK / "phase2/work/section.html"
    stage2 = stage2_path.read_text(encoding="utf-8") if stage2_path.is_file() else ""
    stage3_path = TASK / "phase3/work/section.html"
    stage3 = stage3_path.read_text(encoding="utf-8") if stage3_path.is_file() else ""
    stage4_path = TASK / "phase4/work/section.html"
    stage4 = stage4_path.read_text(encoding="utf-8") if stage4_path.is_file() else ""
    labels = result["labels"]
    by_token = {p["token"]: p for p in pairs}
    matrix = Counter((r["label"], r["status"]) for r in result["rows"])
    descriptions = {"A1": "推理含有可验证的错误", "A2": "推理欠缺必要意图或约束", "B": "动作头偏离正确的规划意图",
                    "C": "导航或评测环境问题", "D": "证据不足或疑难"}
    labels_table = table(("分类", "定义", "场景数", "有效校正"), [
        (label, description, labels[label], matrix[label, "accepted"]) for label, description in descriptions.items()])
    outcomes = {"accepted": "有效", "partial": "部分改善", "ineffective": "无效", "worse": "恶化",
                "excluded": "复核排除", "classified": "仅归因"}
    action_table = table(("动作结论", "A1", "A2"), [
        (title, matrix["A1", status], matrix["A2", status]) for status, title in outcomes.items() if status != "classified"])
    length_table = table(("场景", "原文 → 校正句数", "原文 → 校正词数", "原文 → 校正 assistant 内容 token 数"), [
        (p["token"], *(f'{p["text_shape"]["original"][k]} → {p["text_shape"]["corrected"][k]}'
                       for k in ("sentences", "words", "assistant_content_tokens")))
        for p in sorted(pairs, key=lambda p: p["token"])])
    style_reviews = [(token, row["style"]) for token, row in sorted(spot.items()) if row.get("style")]
    style_table = table(("抽检场景", "风格变化", "复核说明"), [
        (token, escape(style["tone_change"]), escape(style["comment"])) for token, style in style_reviews])
    length_summary = ""
    if pairs:
        old = [p["text_shape"]["original"] for p in pairs]
        new = [p["text_shape"]["corrected"] for p in pairs]
        multisentence = sum(a["sentences"] == 1 and b["sentences"] > 1 for a, b in zip(old, new, strict=True))
        length_summary = (f'通过稿中有 {multisentence} 份从单句变为多句。'
                          f'原文和校正文的中位词数为 {median(a["words"] for a in old):g} 和 '
                          f'{median(a["words"] for a in new):g}。')
    case_table = table(("场景", "分类", "动作结论", "校正后三种子 PDMS", "证据"), [
        (r["token"], r["label"], outcomes[r["status"]],
         f'{by_token[r["token"]]["mean_pdms"]*100:.2f}' if r["token"] in by_token else "—",
         link(WORK / r["review_path"], "归因") + " · "
         + link(WORK / "evidence" / r["token"] / "scene.json", "原文与输入") + " · "
         + link(WORK / "evidence" / r["token"] / "trajectory.png", "基线轨迹")
         + (" · " + link(WORK / "requests" / r["token"] / r["selected_attempt"] / "decision.json", "动作验收")
            if r["token"] in by_token else ""))
        for r in sorted(result["rows"], key=lambda row: (row["label"], row["token"]))])
    smoke = read(WORK / "requests/06134a04fac25952/smoke-gate/decision.json")
    attempts = sum(1 for _ in (WORK/"requests").glob("*/[1-9]/request.json"))
    decisions = [read(p) for p in (WORK/"requests").glob("*/[1-9]/decision.json")]
    supplements = sum(len(receipt["seeds"]) == 3 for receipt in decisions)
    a_total = labels["A1"] + labels["A2"]
    rate = f"{len(pairs)/a_total:.1%}" if a_total else "—"
    late = sum(int(p["attempt"]) > 3 for p in pairs)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen-Drive 第 2 批推理文本校正与动作验收</title>
<style>
:root{{font:16px/1.7 system-ui,sans-serif;color:#192938;background:#f6f8fb}}
body{{margin:0}}main{{max-width:930px;margin:auto;padding:4rem 1.5rem 5rem}}
aside{{position:fixed;top:4.5rem;left:1.5rem;display:grid;gap:.55rem}}
aside a{{font-size:.9rem;text-decoration:none}} a{{color:#195582}}
h1{{font-size:2.2rem;line-height:1.2;margin:0 0 1.4rem;color:#173a53}}
h2{{margin-top:2.8rem;color:#173a53}} .lead{{border-left:4px solid #23827e;background:#e7f4f2;padding:1rem 1.2rem}}
table{{width:100%;border-collapse:collapse;background:#fff;margin:1rem 0}}
td,th{{border-bottom:1px solid #d9e1ea;text-align:center;padding:.5rem .65rem}}th{{background:#e6eef5}}
#classification td:nth-child(2),#classification th:nth-child(2){{text-align:left}}
#style .style-review td:last-child,#style .style-review th:last-child{{text-align:left}}
.phase3-examples :is(td,th):nth-child(2),.phase3-examples :is(td,th):nth-child(3){{text-align:left}}
.supplement-text :is(td,th):nth-child(4){{text-align:left}}
.newpairs{{overflow-x:auto}} .newpairs :is(td,th):nth-child(6){{text-align:left}}
#phase4 .newpairs :is(td,th):nth-child(6){{text-align:center}}
#phase4 .newpairs :is(td,th):nth-child(7),#phase4 .newpairs :is(td,th):nth-child(8){{text-align:left;min-width:16rem}}
summary{{cursor:pointer;color:#195582}}.scroll{{overflow:auto}}
@media(max-width:1230px){{aside{{position:static;display:flex;flex-wrap:wrap;padding:1.25rem}}main{{padding-top:1rem}}}}
</style></head><body>
<aside aria-label="目录">{'<a href="#phase4">校正文最终验收</a>' if stage4 else ''}{'<a href="#phase3">完整低分群体</a>' if stage3 else ''}{'<a href="#phase2">第二阶段诊断</a>' if stage2 else ''}<a href="#classification">失败归因</a><a href="#audit">二次复核</a><a href="#actions">动作验收</a>
<a href="#style">校正文风格和长度</a><a href="#cases">逐场景复核</a><a href="#appendix">方法与复核</a></aside><main>
<h1>Qwen-Drive 第 2 批推理文本校正与动作验收</h1>
{stage4}{stage3}{stage2}
<p class="lead">第一阶段在 NAVSIM v1.1 TRAIN 的 {result["count"]} 个 RL 三种子零分场景中，
{a_total} 个归为推理文本问题，最终获得 <strong>{len(pairs)} 对</strong>通过动作验收的原文和校正文，占 A 类的 {rate}。</p>
<section id="classification"><h2>第一阶段失败归因</h2>{labels_table}
<p>每个场景由对应复核者检查主种子四个历史时刻的三路相机、车辆历史、发布导航、完整推理、提交轨迹和评分器实际模拟轨迹。
提交轨迹合理而评测跟踪引入失败时记为 C。参考状态上的诊断辅助判断，结论以逐场景证据为准。</p></section>
<section id="audit"><h2>二次复核</h2>
<p>对 8 份初审分层抽检 {review_stats["spot"]} 个场景，覆盖不同归因与动作验收结果。
专门复查 {review_stats["d"]} 个初审 D 类场景，最终保留 {labels["D"]} 个待核实。复核共更改 {review_stats["changes"]} 个初审标签。</p>
<p>{link(WORK/"audit/initial.json", "冻结初审")} · {link(WORK/"audit/spot.json", "抽检记录")} · {link(WORK/"audit/d.json", "疑难复核")}</p></section>
<section id="actions"><h2>动作验收</h2>{action_table}
<p>共收录 {attempts} 份逐场景复核校正文，其中 {supplements} 份通过主种子门槛并补跑另两个种子。
每场景最多九份校正文，通过稿中有 {late} 份来自第 4 版或之后。
校正使用原生单候选流程、原模型和各种子对应的原动作噪声。每个种子以相对基线 PDMS 上升、原零分目标恢复满分且碰撞和越界分项不下降为通过条件。
接受一对文本还要求至少一个补跑种子通过，三种子平均 PDMS 提升，且三种子都满足安全项。没有有效配对的 A 类场景按已观测到的最好状态汇总，顺序为部分改善、无效、恶化。</p>
<p>实景冒烟中的原文 token 强制重放逐位复现原动作与评分。校正冒烟验证了主种子通过后自动补跑的完整路径，验收均分为
{smoke["mean_pdms"]*100:.2f}。{link(WORK / "initial-parity.json", "原文复现")} · {link(WORK / "requests/06134a04fac25952/smoke-gate/decision.json", "补种子回执")}</p></section>
<section id="style"><h2>校正文风格和长度</h2><p>{length_summary}
句数按标点计算，词数取展示的推理文本。assistant 内容 token 数来自实际重放，包含思考块标志及段间空白，止于结束符之前。
长度和风格变化用于描述通过稿。</p>
<details class="style-review"><summary>展开 {len(style_reviews)} 份通过稿的风格抽检</summary>{style_table}</details>
<details><summary>展开 {len(pairs)} 份通过稿的长度变化</summary>{length_table}</details></section>
<section id="cases"><h2>逐场景复核</h2><details><summary>展开 {result["count"]} 条场景及证据入口</summary><div class="scroll">{case_table}</div></details></section>
<section id="appendix"><h2>方法与复核</h2>
<p>使用第 1 批 SDK 2.0 正式 RL 预测与 v1.1 TRAIN 最终分数，三种子为 {", ".join(map(str, SEEDS))}。
同一场景以 token 对齐，候选要求三条最终 PDMS 都为零。在单张 PPU 上使用四个推理进程与三个 CPU 评分进程。
初审由 8 个 GPT-6.2-Sol xhigh 完成，另由一个同配置复核者抽检。D 类由一个 GPT-6.2-Astra xhigh 复查。</p>
<p>配对索引保留原预测位置、校正全文与 token 所在回执、噪声摘要和每种子轨迹分项。第 16–31 层的表征提取、差分和权重写入在后续阶段完成。
末端位置留待对比最后一个自然语言 token、assistant 结束符和结束换行。</p>
<p>{link(TASK/"PLAN.md", "实验方案")} · {link(TASK/"REVIEW.md", "分类与校正手册")} · {link(WORK/"population.json", "候选清单")} ·
{link(WORK/"acceptance.json", "全量验收")} · {link(WORK/"accepted-pairs.json", "配对重放索引")}</p></section>
</main></body></html>"""


def main():
    result = audit()
    if result["ready"] != result["count"] or result["errors"]:
        raise SystemExit(f"Outstanding reviews ({result['ready']}/{result['count']}) {result['errors']}")
    initial = read(WORK / "audit/initial.json")
    spot = read(WORK / "audit/spot.json")
    second = read(WORK / "audit/d.json")
    assert set(spot) == {p["token"] for p in read(WORK / "audit/sample.json")}
    assert set(second) == {p["token"] for p in initial["rows"] if p["label"] == "D"}
    final = {p["token"]: p["label"] for p in result["rows"]}
    review_stats = {"spot": len(spot), "d": len(second),
                    "changes": sum(final[p["token"]] != p["label"] for p in initial["rows"])}
    pairs = [pair(row) for row in result["rows"] if row["status"] == "accepted"]
    result["accepted_pairs"] = len(pairs)
    html = render(result, pairs, review_stats, spot)
    for name, contents in (("accepted-pairs.json", {"pairs": pairs}),
                           ("acceptance.json", {"status": "accepted", **result})):
        path = WORK / name
        if not path.exists() or read(path) != contents:
            write(path, contents)
    with atomic(REPORT) as temp:
        temp.write_text(html, encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
