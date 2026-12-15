"""Compare the two continuations against the same released benchmark and E4 baseline."""
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
from statistics import mean

from common import EPOCHS, REC, STEPS, TASK, WORK, digest, phase5, read, write
from report import LINK, MODELS, OUT, evaluate_receipt, replace, table


def coverage():
    data=read(REC/"data.json")
    counts=Counter()
    for epoch in range(1,EPOCHS+1):
        path=WORK/"index"/f"epoch-{epoch}.json"
        assert digest(path)==data["epochs"][path.name]
        manifest=read(path)
        seen=[]
        for i in range(1,STEPS+1):
            row=read(WORK/"train/steps"/f"{(epoch-1)*STEPS+i:04d}.json")
            assert row["epoch"]==epoch and row["valid"]==(64 if i<STEPS else data["tail"])
            seen.extend(row["samples"])
        assert seen==[[item["sample_id"],item["row"][0],item["source"]] for item in manifest]
        counts.update("repair" if "provenance" in x else x["source"] for x in manifest)
    assert counts["repair"]==data["new"]*EPOCHS
    return counts


def quality_summary():
    source=WORK.parent
    accepted=read(source/"qualified.json")
    assert accepted["status"]=="PASS"
    entries={}
    for path in source.glob("*/audit.json"):
        wave=path.parent
        decoded=read(wave/"assembled.json")["decoded"]
        meta=read(wave/"ready.json")
        qualified=read(wave/"qualified.json") if (wave/"qualified.json").is_file() else {"ids":[]}
        episodes=meta["episodes"]
        receipts=[read(wave/"collected"/Path(view["old"]).name)
                  for e in episodes for view in e["views"]]
        entries[wave.name]=dict(attempted=len(episodes),cameras=len(receipts),
                                decoded=decoded, retained=len(qualified["ids"]),
                                by_category=qualified.get("by_category",{}),
                                render_seconds=sum(r["seconds"] for r in receipts))
    assert sum(w["retained"] for w in entries.values())==accepted["total"]
    return entries,accepted["by_category"]


def main():
    training=coverage()
    waves,accepted_by_category=quality_summary()
    first=read(phase5.REC/"result.json")
    assert first["status"]=="PASS"
    original=read(first["models"]["baseline"]["result"])
    assert len(original["rows"])==280
    expected={r["token"]:r for r in original["rows"]}
    assert len(expected)==280
    tokens=defaultdict(list)
    with (TASK/"records/phase3/navsafe-280.jsonl").open() as stream:
        for row in map(json.loads,stream):
            tokens[row["category"]].append(row["token"])
    assert {k for keys in tokens.values() for k in keys}==expected.keys()
    baseline=first["baseline"]
    models={}
    categories=defaultdict(dict)
    for label in MODELS[1:]:
        receipt, rows, config=evaluate_receipt(label)
        assert config==first["protocol"] and rows.keys()==expected.keys()
        checkpoint=read(WORK/"train"/f"epoch-{int(label[1]):02d}"/"accepted.json")
        assert checkpoint["sha256"]==receipt["checkpoint_sha256"]
        s=receipt["summary"]
        ds=s["driving_score_mean"]
        models[label]=dict(ds=ds, change_from_baseline=ds-baseline, change_from_v1=ds-first["models"][label]["ds"],
                           success=s["success_rate"],termination=s["terminations"], checkpoint=receipt["checkpoint"],
                           result=receipt["result"])
        for category, keys in tokens.items():
            assert len(keys)==10
            categories[category][label]=mean(float(rows[key]["score"]) for key in keys)
    best=max(models,key=lambda k:models[k]["ds"])
    v1best=first["best_epoch"]
    chosen=max([("baseline","baseline",baseline),("v1",v1best,first["models"][v1best]["ds"]),
                ("v2",best,models[best]["ds"])],key=lambda x:x[2])
    paired = []
    for label,r in models.items():
        orig=first["models"][label]
        paired.append([label,f'{orig["ds"]:.2f}',f'{r["ds"]:.2f}',f'{r["change_from_v1"]:+.2f}',
                       f'{r["change_from_baseline"]:+.2f}',f'{orig["success"]:.1%}',f'{r["success"]:.1%}',
                       r["termination"].get("off_drivable",0),r["termination"].get("contact_at_fault",0)])
    write(REC/"result.json",dict(status="PASS",baseline=baseline,first_best=v1best,second_best=best,selected=chosen,
                                training=training,video_quality=waves,accepted_by_category=accepted_by_category,
                                models=models,categories=categories))
    result_table = table(["轮次","第一版 DS","第二版 DS","同轮差值","较原权重","第一版成功率",
                          "第二版成功率","第二版驶出可行驶区域","第二版有责碰撞"],paired)
    class_rows=[]
    for cat,scores in sorted(categories.items()):
        base=first["categories"][cat]["baseline"]
        previous=first["categories"][cat][v1best]
        current=scores[best]
        class_rows.append([cat,f"{base:.2f}",f"{previous:.2f}",f"{current:.2f}",f"{current-previous:+.2f}"])
    class_table=table(["二级场景","原权重","第一版最佳轮","第二版最佳轮","两版差值"],class_rows)
    wave_table=table(["生成批次","候选样本","重生成镜头","通过原生解码","训练采用","生成卡时"],
                    [[name,r["attempted"],r["cameras"],r["decoded"],r["retained"],f'{r["render_seconds"]/3600:.2f}']
                     for name,r in sorted(waves.items())])
    category_table=table(["二级场景","新增合格视频"],sorted(accepted_by_category.items()))
    block=f"""<!-- phase6-start -->
<h2 id="phase6">第六阶段 · 视频修复与第二版续训</h2>
<p>沿用同一旧 nCoC 权重、保持集和训练方式，第二版每轮多用 {training["repair"]//EPOCHS} 条通过验收的修复视频。旧权重新版 NavSafe DS 为 {baseline:.2f}。第一版最佳轮为 {escape(v1best)}，DS 为 {first["models"][v1best]["ds"]:.2f}。第二版最佳轮为 {escape(best)}，DS 为 {models[best]['ds']:.2f}。最终选用 {escape(chosen[0])} {escape(chosen[1])}。</p>
{result_table}
<p>各组权重采用同一 280 场、主种子 20261122 和评测参数。两版都以 NavSafe 参与选模，续训效果适用于这一评测范围。</p>
<details><summary>28 个二级场景，每类 10 场</summary>{class_table}</details>
<details><summary>修复视频的类别、通过量与算力</summary>
{category_table}{wave_table}
<p>生成卡时按已完成镜头记录的实际生成时间求和，模型加载、装配和质检另计。重点修复自行车与来车的朝向，并检查落点、原道路上的遮挡和原生训练解码。</p>
<p><a href="{LINK}records/phase6/dsw-pair.jpg">同向骑行修复对照</a> · <a href="{LINK}records/phase6/dsw-cross-context.jpg">路口新片与原片</a> · <a href="{LINK}records/phase6/dsw-multiview-context.jpg">双镜头落点失败</a></p>
</details>
<p><a href="{LINK}work/phase6/qualified.json">新增样本清单</a> · <a href="{LINK}records/phase6/fit/data.json">两版数据核对</a> · <a href="{LINK}records/phase6/fit/result.json">第二版评测与权重</a></p>
<!-- phase6-end -->
"""
    html=OUT.read_text()
    begin=html.find("<!-- phase6-start -->")
    if begin>=0:
        end=html.index("<!-- phase6-end -->",begin)+len("<!-- phase6-end -->")
        html=html[:begin]+html[end:]
    if 'href="#phase6"' not in html:
        html=html.replace("</nav>",'<a href="#phase6">修复与复训</a></nav>',1)
    replace(OUT,html.replace("</main>",block+"</main>",1))
    path=TASK/"PLAN.md"
    plan=path.read_text().replace("**状态为已获准执行。** 第五阶段的训练与逐轮评测继续完成。","**状态为补生成、第二版训练与逐轮评测均已验收。**",1)
    replace(path,plan)
    print(read(REC/"result.json"))


if __name__=="__main__":
    main()

