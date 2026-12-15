"""Pair every closed-loop evaluation by token and add training results to the task report."""
import csv
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
import statistics

from common import REC, TASK, WORK, EPOCHS, STEPS, digest, read, write

MODELS = ["baseline","e1","e2","e3","e4"]
OUT = TASK.parent/"doc/work-output"/TASK.name/"report.html"
LINK = "../../../"+TASK.name+"/"


def replace(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content)
    temp.replace(path)


def evaluate_receipt(model):
    attempts = sorted((WORK/"navsafe"/model).glob("*/full-accepted.json"))
    path = attempts[-1]
    receipt = read(path)
    assert receipt["status"]=="PASS" and receipt["seed"]==20261122 and receipt["coverage"]==280
    result_path = Path(receipt["result"])
    result = read(result_path)
    config = result["config"]
    protocol = {k:config[k] for k in ("mode","code","data","seed","frames","harmonizer","lanes","renderers","drivers")}
    protocol["driver_sha256"] = config["driver"]["sha256"]
    scores = result_path.with_name("report.tsv")
    with scores.open() as stream:
        rows = list(csv.DictReader(stream,delimiter="\t"))
    assert len({r["token"] for r in rows})==len(rows)==280
    assert all(r["status"]=="scored" for r in rows)
    return receipt, {r["token"]:r for r in rows}, protocol


def coverage():
    total = Counter()
    proof = read(REC/"data.json")
    for epoch in range(1,EPOCHS+1):
        manifest = WORK/"index"/f"epoch-{epoch}.json"
        assert digest(manifest)==proof["epochs"][manifest.name]
        rows = read(manifest)
        actual = []
        for step in range((epoch-1)*STEPS+1,epoch*STEPS+1):
            r = read(WORK/"train/steps"/f"{step:04d}.json")
            assert (r["step"],r["epoch"])==(step,epoch)
            assert r["valid"]==len(r["samples"])==(64 if step%STEPS else 22)
            actual.extend(r["samples"])
        assert actual==[[r["sample_id"],r["row"][0],r["source"]] for r in rows]
        total.update(s[-1] for s in actual)
    return total


def table(headers, rows):
    def cells(values, tag):
        return "<tr>"+"".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)+"</tr>"
    return '<div class="scroll"><table>'+cells(headers,"th")+"".join(cells(row,"td") for row in rows)+"</table></div>"


def main():
    exposure = coverage()
    values = {model:evaluate_receipt(model) for model in MODELS}
    baseline, origin, protocol = values["baseline"]
    base = baseline["summary"]["driving_score_mean"]
    best_epoch = max(MODELS[1:],key=lambda key:values[key][0]["summary"]["driving_score_mean"])
    chosen = best_epoch if values[best_epoch][0]["summary"]["driving_score_mean"] > base else "baseline"
    with (TASK/"records/phase3/navsafe-280.jsonl").open() as stream:
        import json
        groups = defaultdict(list)
        for row in map(json.loads,stream):
            groups[row["category"]].append(row["token"])
    assert {k for group in groups.values() for k in group}==origin.keys() and len(groups)==28
    assert all(len(v)==10 for v in groups.values())
    items, comparisons = [], {}
    for name,(receipt,rows,config) in values.items():
        assert rows.keys()==origin.keys() and config==protocol
        if name!="baseline":
            proof = read(WORK/"train"/f"epoch-{int(name[1]):02d}"/"accepted.json")
            assert proof["sha256"]==receipt["checkpoint_sha256"]
        metrics = receipt["summary"]
        delta = metrics["driving_score_mean"]-base
        term = metrics["terminations"]
        gains = sum(origin[k]["success"]=="no" and r["success"]=="yes" for k,r in rows.items())
        losses = sum(origin[k]["success"]=="yes" and r["success"]=="no" for k,r in rows.items())
        items.append([name, f'{metrics["driving_score_mean"]:.2f}',f"{delta:+.2f}",f'{metrics["success_rate"]:.1%}',
                      *(term.get(x,0) for x in ("goal_reached","off_drivable","contact_at_fault","contact_not_at_fault","deadlock")),gains,losses])
        comparisons[name] = dict(ds=metrics["driving_score_mean"],delta=delta,success=metrics["success_rate"],
                                 termination=term,gains=gains,losses=losses,
                                 checkpoint=receipt["checkpoint"],result=receipt["result"])
    details = {}
    for cat, keys in sorted(groups.items()):
        details[cat]={name:statistics.mean(float(rows[k]["score"]) for k in keys) for name,(_,rows,_) in values.items()}
    write(REC/"result.json",dict(status="PASS",baseline=base,selected=chosen,best_epoch=best_epoch,seed=20261122,
                                 exposure=exposure,protocol=protocol,models=comparisons,categories=details))
    main_table = table(["权重","DS","较基线","成功率","到达目标","驶出可行驶区域","有责碰撞","无责碰撞","僵局","转为成功","转为失败"],items)
    cat_table = table(["类别","基线","E1","E2","E3","E4"],
                      [[cat,*(f"{row[name]:.2f}" for name in MODELS)] for cat,row in details.items()])
    best = comparisons[best_epoch]
    base_offroad = baseline["summary"]["terminations"].get("off_drivable",0)
    offroad = [comparisons[name]["termination"].get("off_drivable",0) for name in MODELS[1:]]
    offroad_text = (
        f"四轮各有 {min(offroad)} 至 {max(offroad)} 场以驶出可行驶区域结束，基线为 {base_offroad} 场。"
    )
    improving = [category for category,row in details.items()
                 if all(row[name] > row["baseline"] for name in MODELS[1:])]
    class_text = (
        f"{'、'.join(improving)} 在四轮中均高于各自基线。每类包含 10 个回合。"
        if improving else ""
    )
    block = f"""<!-- phase5-start -->
<h2 id="phase5">第五阶段 · 混合数据续训与 NavSafe</h2>
<p>旧 nCoC E4 的新版 NavSafe 基线为 {base:.2f}。续训最佳轮次为 {escape(best_epoch)}，DS 为 {best['ds']:.2f}，相对基线变化 {best['delta']:+.2f}。最终选用 {escape(chosen)}。各权重均评测 280 场，采用同一主种子 20261122、Harmonizer 和新版让行豁免。</p>
{main_table}
<p>训练完成 4 轮、752 次更新。使用 {exposure['wm']:,} 次世界模型编辑样本、{exposure['real']:,} 次实拍原轨迹样本、{exposure['relabel']:,} 次实拍重规划样本和 {exposure['replay']:,} 次保持样本。分差衡量混合数据续训的整体效果。</p>
<p>{offroad_text}{class_text}</p>
<details><summary>28 个二级场景的驾驶分，每类 10 场</summary>{cat_table}</details>
<p><a href="{LINK}PLAN.md">第五阶段配方与记录</a> · <a href="{LINK}records/phase5/result.json">配对统计与逐场回执位置</a> · <a href="{LINK}records/phase5/data.json">数据摘要</a></p>
<!-- phase5-end -->
"""
    text = OUT.read_text()
    start = text.find("<!-- phase5-start -->")
    if start != -1:
        end = text.index("<!-- phase5-end -->",start) + len("<!-- phase5-end -->")
        text = text[:start]+text[end:]
    if 'href="#phase5"' not in text:
        text = text.replace("</nav>",'<a href="#phase5">续训和 NavSafe</a></nav>',1)
    assert "</main>" in text
    text = text.replace("</main>",block+"</main>",1)
    replace(OUT,text)
    plan = TASK/"PLAN.md"
    text = plan.read_text().replace("**状态为正式训练已启动、新版基线已入队。**",
                                    "**状态为四轮训练和五次 NavSafe 评测均已验收。**",1)
    replace(plan,text)
    nav = TASK.parent/"doc/研究导航.md"
    text = nav.read_text()
    if f"../{TASK.name}/PLAN.md" not in text:
        text = text.rstrip() + (
            f"\n\n- **第二批 NavSafe 世界模型数据合成与 nCoC 续训**。完成六视角训练数据生成、"
            f"专家轨迹重标和视频复核，使用混合数据续训旧 nCoC E4，按新版 NavSafe 评测原权重及四轮新权重。"
            f"[任务包](../{TASK.name}/PLAN.md) · [正式报告](work-output/{TASK.name}/report.html)\n"
        )
        replace(nav,text)
    print(read(REC/"result.json")["models"])


if __name__=="__main__":
    main()
