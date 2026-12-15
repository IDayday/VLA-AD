"""Render the ranked-pair experiment report from signed scientific receipts."""
import csv
from html import escape
from datetime import datetime, timezone
import os
from pathlib import Path

from source import HOME, ORIGINAL, read


PROJECT=HOME.parent
OUT=PROJECT/"doc/work-output"/HOME.name
RANKED=ORIGINAL/"results/evening-scorecard/closed-deployment/qualifying-combinations.csv"
NAVSAFE=ORIGINAL/"runtime/edge-external/navsafe/human-final-a/matched-with-b/complete.json"
NAMES={"p6-r3":"原版 1+1+4 候选、3 参考","p5-r3":"1+1+3 候选、3 参考","p4-r3":"1+1+2 候选、3 参考",
       "p3-r3":"1+1+1 候选、3 参考","p6-r2":"1+1+4 候选、2 参考","p6-r1":"1+1+4 候选、1 参考"}
BASELINES={"v1":("A_v1",12146),"v2":("B_v2",12146),"navhard":("B_navhard",5912),"hug":("B_hug",436)}


def href(path,name):
    return f'<a href="{escape(os.path.relpath(path,OUT))}">{escape(name)}</a>'


def natives(file, protocol, rows):
    if not file.is_file():
        return {}
    d=read(file)
    if d["protocol"]!=protocol or d["scenes"]!=rows or not d["full_split_covered"]:
        raise ValueError(f"Invalid full benchmark receipt {file}")
    return {name:(entry["value"],file) for name,entry in d["models"].items()}


def score(variant, protocol, mode="original"):
    kind="NAVHARD" if protocol=="navhard" else "TEST"
    path=HOME/"results"/mode/kind/"official"/protocol/"complete.json"
    role="A" if protocol=="v1" else "B"
    value=natives(path,protocol,BASELINES[protocol][1])
    return value.get(role+"-"+variant)


def hugsim(variant, mode="original"):
    path=HOME/"results/hugsim"/f"c4-scale-{mode}-b-{variant}"/"full/complete.json"
    if not path.is_file():
        return None
    bundle=read(path)
    if bundle["scenes"]!=436 or bundle["controller"]!="corrected_heading_v1":
        raise ValueError(f"Unexpected HUGSIM protocol {path}")
    return bundle["scores"]["hdscore"],path


def fmt(entry, original=None, places=6):
    if not entry:
        return "待跑齐"
    val,path=entry
    shown=href(path,f"{val:.{places}f}")
    if original is not None:
        shown+=f'<br><small>{val-original:+.{places}f}</small>'
    return shown


def extension(root):
    result=HOME/"results/alpasim"/root/"aggregate/complete.json"
    if not result.is_file():
        return {}
    data=read(result)
    assert data["scenes"]==875 and data["status"]=="ALPASIM_EVAL875_G2_OFFICIAL_COMPLETE"
    return {k.replace("-p6-r3","").rsplit("-",1)[-1]:(v,result) for k,v in data["scores"].items()}


def alpa_progress(mode):
    root=HOME/"results/alpasim"/mode
    bins=(root/"gate",*(root/f"shard-{i:02}" for i in range(8)))
    total=0
    for folder in bins:
        proof=folder/"accepted.json"
        if not proof.is_file():
            continue
        value=read(proof)
        assert value["status"]=="VERIFIED_REAL_ALPASIM_ROLLOUTS"
        total+=value["scenes"]
    if total>875:
        raise ValueError("Unexpected 875-clip evaluation coverage")
    return total


def rows(headers, data):
    tr=lambda tag,values: "<tr>"+"".join(f"<{tag}>{cell}</{tag}>" for cell in values)+"</tr>"
    return '<div class="scroll"><table><thead>'+tr("th",headers)+'</thead><tbody>'+''.join(tr("td",r) for r in data)+'</tbody></table></div>'


def publish():
    OUT.mkdir(exist_ok=True,parents=True)
    with RANKED.open(encoding="utf-8-sig") as file:
        row=next(csv.DictReader(file))
    assert row["A_id"]=="human-six-e10-a00" and row["B_id"]=="proposal-ensemble-se2-mean"
    ns=read(NAVSAFE)
    assert ns["scenes"]==280 and ns["first_camera_history_and_state_verified_on_each_case"]
    baseline_metrics={name:float(row[key]) for name,(key,_) in BASELINES.items()}
    comparison=[]
    for key,note in NAMES.items():
        values=[]
        for protocol in BASELINES:
            result=baseline_metrics[protocol]
            if key=="p6-r3":
                values.append(f"{result:.6f}")
            else:
                evaluated=hugsim(key) if protocol=="hug" else score(key,protocol)
                values.append(fmt(evaluated,result))
        comparison.append([note,*values])
    paired=HOME/"results/original/paired-differences.json"
    paired_hug=HOME/"results/hugsim/paired-effects.json"
    hap=read(paired_hug) if paired_hug.is_file() else {}
    external_pairs=HOME/"results/external-paired-differences.json"
    source=read(HOME/"inputs/simscale/manifest.json")
    synthetic_data=HOME/"results/simscale-training/full/complete.json"
    if synthetic_data.exists():
        admitted=f"有效对齐的合成样本 {read(synthetic_data)['rows']:,} 条"
    else:
        capture=HOME/"results/simscale-capture"
        g2, teacher=(sum(read(path)["usable"] for path in (capture/k).glob("shard-*/complete.json"))
                      for k in ("features","teacher"))
        admitted=f"已验收的 G2 特征 {g2:,} 条，教师标签 {teacher:,} 条，待全部按样本身份求交集"
    a,b=(ns["aggregate"][k]["DS"] for k in (row["A_id"],row["B_id"]))
    original_alpa=extension("original")
    synthetic_alpa=extension("synthetic")
    synthetic_ns=HOME/"runtime/edge-external/navsafe/synthetic/aggregate/complete.json"
    if synthetic_ns.exists():
        native=read(synthetic_ns)
        assert native["scenes"]==280
        navsafe={name.rsplit("-",3)[-3]:(row["score"],synthetic_ns) for name,row in native["native"].items()
                 if row["valid"]}
        ns_counts={name.rsplit("-",3)[-3]:row["valid"] for name,row in native["native"].items()}
    else:
        navsafe, ns_counts={}, {}

    def synthetic_navsafe(role, reference):
        count=ns_counts.get(role,280)
        shown=fmt(navsafe.get(role),reference if count==280 else None)
        return shown if count==280 else shown+f"<br><small>{count}/280 场得到原生分数</small>"
    waymo={}
    for role in ("a","b"):
        receipt=HOME/"results/waymo/synthetic/heads"/f"c4-scale-synthetic-{role}-p6-r3/dlc/accepted.json"
        if receipt.exists():
            record=read(receipt)["results"]["paired"]
            assert record["count"]==479
            waymo[role]=(record["rfs_overall"],receipt)
    rollouts=[
        ["原版 A",f"{a:.6f}",fmt(original_alpa.get("a")),row["A_waymo"]],
        ["原版 B",f"{b:.6f}",fmt(original_alpa.get("b")),row["B_waymo"]],
        ["SimScale A",synthetic_navsafe("a",a),fmt(synthetic_alpa.get("a"),original_alpa.get("a",(None,))[0]),fmt(waymo.get("a"),float(row["A_waymo"]))],
        ["SimScale B",synthetic_navsafe("b",b),fmt(synthetic_alpa.get("b"),original_alpa.get("b",(None,))[0]),fmt(waymo.get("b"),float(row["B_waymo"]))],
    ]
    scaled={protocol:hugsim("p6-r3","synthetic") if protocol=="hug" else score("p6-r3",protocol,"synthetic")
            for protocol in BASELINES}
    added=[fmt(scaled[protocol],val) for protocol,val in baseline_metrics.items()]
    main_names={"v1":"v1 PDMS","v2":"v2 ePDMS","navhard":"NavHard","hug":"HUGSIM"}
    verified=[f"{main_names[key]} {entry[0]:.5f}（{entry[0]-baseline_metrics[key]:+.5f}）"
              for key,entry in scaled.items() if entry]
    main_summary="，".join(verified) if verified else "合成数据运行中"
    if verified:
        main_summary="加入 SimScale 后，"+main_summary+"。"
    effects = []
    nav_effects=read(paired) if paired.is_file() else {}
    ext_effects=read(external_pairs) if external_pairs.is_file() else {}
    for variant, note in NAMES.items():
        if variant == "p6-r3":
            continue
        record=[]
        for protocol in BASELINES:
            role="A" if protocol=="v1" else "B"
            if protocol=="hug":
                result=hap.get("c4-scale-original-b-"+variant,{}).get("metrics",{}).get("hdscore")
            else:
                result=nav_effects.get(protocol,{}).get("scores",{}).get(role+"-"+variant)
                if result and protocol=="navhard":
                    result=result["overall"]
            if result:
                low, high = result["ci95"]
                record.append(f"[{low:+.5f}, {high:+.5f}]")
            else:
                record.append("待跑齐")
        effects.append([note,*record])
    hug_breakdown=[]
    for metric, label in (("hdscore","HD-Score"),("rc","路线完成 RC"),("nc","无碰撞 NC"),
                          ("dac","行驶区域合规 DAC"),("ttc","碰撞时间 TTC"),("c","舒适 C"),("pdms","PDMS")):
        result=hap.get("c4-scale-synthetic-b-p6-r3",{}).get("metrics",{}).get(metric)
        if result:
            low, high = result["ci95"]
            hug_breakdown.append([label,f"{result['original']:.6f}",f"{result['mean']:.6f}",
                                  f"{result['difference']:+.6f}",f"[{low:+.6f}, {high:+.6f}]"])
    hug_details=('<details><summary>扩充版 HUGSIM 的 436 场分项</summary>'
                 +rows(("分项","原版 B","扩充 B","分数变化","配对 95% 区间"),hug_breakdown)+'</details>'
                 if hug_breakdown else "")
    ext_rows=[]
    for protocol, title in (("navsafe","NavSafe-∞ DS"),("alpasim","AlpaSim Scene Score"),("waymo","Waymo RFS")):
        for role, effect in sorted(ext_effects.get(protocol,{}).items()):
            low, high = effect["ci95"]
            ext_rows.append([title,role.upper(),f"{effect['difference']:+.6f}",f"[{low:+.6f}, {high:+.6f}]",str(effect["pairs"])])
    paired_external=(rows(("指标","角色","扩充版变化","配对 95% 区间","配对数"),ext_rows) if ext_rows else "")
    stamp=datetime.now(timezone.utc).isoformat(timespec="minutes")
    (OUT/"index.html").write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第 1 组的 SimScale 扩充和减头试验</title><style>*{{box-sizing:border-box}}body{{margin:0;background:#f4f7f3;color:#193a2c;font:16px/1.68 system-ui,sans-serif}}
main{{max-width:1170px;margin:auto;display:grid;grid-template-columns:172px minmax(0,1fr);gap:26px;padding:32px 18px 68px}}nav{{align-self:start;position:sticky;top:25px;border-left:3px solid #08735f;padding:5px 14px}}nav a{{display:block;margin:4px 0}}
a{{color:#08614b}}h1{{margin-top:0;line-height:1.2;font-size:clamp(26px,4vw,42px)}}h2{{margin-top:38px}}.lead{{background:#e0f1e6;border-left:4px solid #178669;padding:10px 15px}}
.scroll{{overflow:auto;border:1px solid #d4ded8;border-radius:9px;background:white}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}th,td{{padding:8px 12px;border-bottom:1px solid #e1e9e4;text-align:center}}th{{background:#18513e;color:white}}tr:nth-child(even){{background:#f4f8f6}}th:first-child,td:first-child{{text-align:left}}small{{color:#47675b}}
@media(max-width:680px){{main{{display:block;padding:16px 11px}}nav{{position:static;margin-bottom:22px}}nav a{{display:inline;margin-right:8px}}}}</style>
<main><nav aria-label="目录"><strong>目录</strong><a href="#heads">减头实测</a><a href="#scale">合成数据扩充</a><a href="#external">外部评估</a><a href="#evidence">回执与配置</a></nav><article>
<h1>第 1 组的 SimScale 扩充与减头</h1><p>快照 {stamp} UTC</p>
<p class="lead"><strong>{main_summary}</strong> 原版 NavSafe 的 A01 为 {a:.6f}，B04 为 {b:.6f}，两套均为同一名册 280 场。{href(NAVSAFE,'团队 PPU 原生回执')}</p>
<section id="heads"><h2>减头实测</h2><p>权重与读出参数冻结。候选头保留 271011、271012，依次从种子 271071–271074 保留前 3、2、1 个。参考按 270991、270992、270993 的原顺序分别保留前 2 个和第 1 个。分数下方为相对同协议原版的差。</p>
{rows(('保留头数','A v1 PDMS','B v2 ePDMS','B NavHard','B HUGSIM'),comparison)}
<details><summary>减头差值的配对 95% 区间</summary><p>NAVTEST 按 44 个录制、NavHard 按 34 个录制、HUGSIM 按 81 个场景重建聚类。NavHard 保留两级原生分数和场景分组权重。</p>
{rows(('保留头数','A v1 PDMS','B v2 ePDMS','B NavHard','B HUGSIM'),effects)}</details></section>
<section id="scale"><h2>合成数据扩充</h2><p>本地登记 {source['rows']:,} 条可追溯合成记录，覆盖 {source['parent_recordings']} 个训练录制，{source['by_family']['pdm']:,} 条 PDM 和 {source['by_family']['recovery']:,} 条 recovery。{admitted}。保留原配方实拍训练场及原 A01/B04 推理规则。{href(HOME/'inputs/simscale/manifest.json','样本来源和隔离核对')}</p>
{rows(('方案','A v1 PDMS','B v2 ePDMS','B NavHard','B HUGSIM'),[['加入 SimScale',*added]])}
<p>{href(HOME/'results/synthetic/paired-differences.json','扩充版的开环配对差值和区间') if (HOME/'results/synthetic/paired-differences.json').is_file() else ''}</p>
<p>三个参考头和四个同族候选头用合成伪专家数据重训。另两个候选头沿用原权重。它们的原配方要求同一实际候选获得原生 v1/v2 校准标签，当前合成记录可核查的后续为四秒，v1 原评分构建读取五秒。</p>{hug_details}</section>
<section id="external"><h2>外部评估</h2>{rows(('配置','NavSafe-∞ DS（280场）','AlpaSim Scene Score（875场）','Waymo 验证 RFS（479帧）'),rollouts)}
{paired_external}
<p>AlpaSim 原版已验收的 A/B 配对回合覆盖 {alpa_progress('original')}/875 场，扩充版覆盖 {alpa_progress('synthetic')}/875 场。成绩由 875 场原生结果汇总。{href(HOME/'results/alpasim/original/engineering/accepted.json','原 A/B 单卡验收')}</p></section>
<section id="evidence"><h2>回执与配置</h2><p>{href(HOME/'PLAN.md','研究计划')} · {href(HOME/'results/ablation-smoke.json','实际特征逐位复验')} · {href(RANKED,'原第 1 组全量成绩')} · <a href="https://github.com/valeoai/DrivoR#scaling-results">DrivoR 官方扩充结果</a> · <a href="https://github.com/OpenDriveLab/SimScale">SimScale 公开项目</a></p></section>
</article></main></html>''',encoding="utf-8")
    print(OUT/"index.html",flush=True)


if __name__=="__main__":
    publish()
