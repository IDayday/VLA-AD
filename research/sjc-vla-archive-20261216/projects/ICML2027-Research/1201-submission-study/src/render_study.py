"""Build the Chinese study report from inspectable native receipts and recorded decisions."""
import argparse
from datetime import datetime,timezone
from html import escape
import os
from pathlib import Path
from study_common import TASK,PROJECT,load

DEST=PROJECT/"doc/work-output/1201-submission-study"


def link(label,path):
    path=Path(path)
    if not path.is_absolute():path=TASK/path
    if not path.exists():raise FileNotFoundError(path)
    return '<a href="'+escape(os.path.relpath(path,DEST),quote=True)+'">'+escape(label)+'</a>'


def table(head,rows,long=()):
    h="".join(f'<th class="{("text" if i in long else "num")}">{v}</th>' for i,v in enumerate(head))
    cells=[]
    for row in rows:
        cells.append("<tr>"+"".join(f'<td class="{("text" if i in long else "num")}">{v}</td>' for i,v in enumerate(row))+"</tr>")
    return '<div class="scroll"><table><thead><tr>'+h+'</tr></thead><tbody>'+"".join(cells)+"</tbody></table></div>"


def group(section,title,body):
    return f'<section id="{section}"><h2>{title}</h2>{body}</section>'


def paragraph(body):return "<p>"+body+"</p>"


def render():
    family=load(TASK/"results/cross-acquisition/smoke/development/m-36ad052f32ae-near.json")
    records=load(TASK/"inputs/hug/recording-classes.json")
    nusc=load(TASK/"results/nuscenes/development-decisions.json")
    nav=load(TASK/"results/native/sparse-dev/budget2.json")
    scope=load(TASK/"inputs/external-asset-ledger.json")
    val=load(TASK/"results/decision-arithmetic.json")
    formal_path=TASK/"results/study-verdict.json"
    final=load(formal_path) if formal_path.is_file() else None
    secs=[]
    if final is None:
        verdict="多模型场景出现了真实选择空间，跨候选节省仍待确认"
        summary=("在一个真实重建上，同一段相机历史产生的八条 Qwen 轨迹都在相同的四种交通干预下失败。"
                 "加入两个 Alpamayo 1.5 样本后，其中一条只在一种干预下失败。"
                 "最强逐动作查询和跨动作查询都用 21 次真实评分找到这条动作。"
                 "这个例子证明菜单里可以有值得选择的动作，也说明已有逐动作方法是必要对照。")
        stage="开发证据与盲测设计"
    else:
        verdict=escape(final["headline"]);summary=escape(final["summary"]);stage=escape(final["status_zh"])
    secs.append(("question","研究问题",group("question","一次反馈能为哪些候选提供监督？",
        paragraph("同一个驾驶模型，面对同一段视觉历史，可以提出数条动作。前车可能继续行驶，也可能减速。训练时若要知道哪条动作更好，最直接的办法是把每条动作放进每个交通世界逐项评分。这里研究哪些评分可以由已获得的反馈严格推出，以及省下这些评分后，选出来的动作是否真的更好。")+
        paragraph("第一种目标是补全所有世界与动作的成败表。第二种目标是确定六种压力测试中失败次数最少的动作，风险相同则取四秒前向进度更大的动作。一次查询可同时减少两种目标的不确定性，它们需要的查询数可以不同。")+paragraph(link("科学判据","notes/decision-contract.md")+" · "+link("动作选择定义","notes/hug-decision.md")))))
    secs.append(("methods","方法与信息条件",group("methods","可用信息决定怎样复用",
        table(["接口","学习者在执行前可见的信息","使用的对照"],[
         ["单比特","候选控制和运动、前车的相对运动程序、车距及尺寸范围","逐动作 Bayes 查询、固定顺序、GBS、EC²、Lazy 选择与真值穷举"],
         ["可读几何","实际前车框、地图、静态碰撞场和目标自车运动","用空间索引计算全部标签，分别计前景、加载和热缓存时间"],
         ["反应式仿真","初态、可调用的交通转移和已执行分支的全轨迹","原生整场、前缀及逐车缓存、局部重算、整段守卫与拒答回退"]],long=(1,2))+
        paragraph("在外生交通中，失败可以来自前车接触，也可以来自动作自身的其他失败条件。若该动作在一个世界通过，即可排除该组世界共用的背景失败。方法保留与全部反馈相容的前车布局和动作私有失败位。只有每一种相容解释都同意时，才标为确定。给出一个可实现的相反布局，就能说明额外查询的必要性。")+
        paragraph("反应式交通另做检查。对每辆车每一步，核对激活范围、可能新出现的近邻、原生更新顺序和传给跟车模型的实际参数。若这些输入等价，复用已执行分支的交通响应，再用目标动作评分。若检查失败，实际重新运行相应转移。")+
        paragraph(link("查询模型、证明及适用范围","notes/acquisition-theory.md")+" · "+link("赢家证书与强基线","notes/acquisition-decision-review.md")+" · "+link("反应式守卫及反例","notes/acquisition-trace.md")))))
    src_img=TASK/"paper/figures/development-menu.png"
    figure='<figure><img src="'+escape(os.path.relpath(src_img,DEST))+'" alt="八条 Qwen 与两条 Alpamayo 轨迹的前向位移及六种交通世界下的原生通过和失败表"><figcaption>左为实际跟踪后的前向位移，右为同一重建的完整原生回执。P 为通过，F 为失败。Q1 至 Q8 为 Qwen，A、B 为 Alpamayo。</figcaption></figure>'
    secs.append(("menu","一个能逐格核对的实例",group("menu","不同模型带来的动作差异",figure+
        paragraph("这是已开的 Waymo 重建开发例。六个世界都从相同的前车位置和速度出发。八个 Qwen 样本的失败次数为 "+str(family["risk_per_slot"][:8])+"，两个 Alpamayo 样本为 "+str(family["risk_per_slot"][8:])+"。所有 60 个原生结果均有回执，另外用完整场景几何核对。单靠公共的速度与候选先验，在本例也可能猜中最佳动作。正确猜测与能证明没有其他赢家分别记录。")+
        paragraph(link("原始 Qwen 查询","results/hug/development/m-36ad052f32ae-near.json")+" · "+link("Alpamayo 全部十二项原生评分","results/nuscenes/cross-hug/six-world/m-36ad052f32ae-near.json")+" · "+link("两个决策策略的独立实发记录","results/cross-acquisition/smoke-live/m-36ad052f32ae-near.json")))))
    q=nav["incremental_policy_pdms_95_by_drive"]
    completed_dev=[load(p) for p in (TASK/"results/hug/development").glob("*.json")]
    all_dev=len(completed_dev)
    dev_cells=sum(r["methods"]["exhaustive"]["n_queries"] for r in completed_dev)
    dev_hits=sum(sum(sum(w) for w in r["methods"]["exhaustive"]["values"]) for r in completed_dev)
    dev_baseline=sum(r["methods"]["local_optimal"]["n_queries"] for r in completed_dev)
    dev_joint=sum(r["methods"]["gbs"]["n_queries"] for r in completed_dev)
    secs.append(("real","开发证据",group("real","哪些观察已得到真实数据支持",
        table(["检验","独立单位或分母","已验证的结果"],[
          ["HUGSIM 八候选",f"{all_dev} 个开发重建，{dev_cells} 项标签",f"其中 {dev_hits} 项原生失败。默认同先验下，逐动作方法实际问 {dev_baseline} 次，跨动作 GBS 问 {dev_joint} 次。完整几何的热缓存另计。"],
          ["nuScenes 自然动作","6 条新开发行程，60 条原生轨迹","5 条行程中十个候选均无逐拍碰撞，1 条行程中十个候选均有碰撞。"],
          ["NAVSIM 等预算学生",f'{nav["evaluation_cases"]:,} 个旧调参场景，{nav["evaluation_drives"]} 条行程',f'每场支付两条真值时，残差监督相对同先验学生的 PDMS 差为 {nav["incremental_policy_pdms_pp"]:+.3f}，配对区间 [{q[0]:+.3f}, {q[1]:+.3f}]。'],
          ["真实反应式交通","已开夹车、密集跟车和相机候选窗口","简单地跨动作复制背景有可重放的错误。逐车增量和整段证明都能省计算，开发阶段主要节省来自同一动作的不同交通世界。"],
          ["SMART 学习式交通","4 条不同的开发录制，2 条有真实相机候选","有效模型输入缓存能跨部分不同原始输入生效。开发的四个末块中，完整 2,048 种运动 token 仍各有可碰撞解释，额外免掉的网络前向为零。"],
          ["Waymo 真人三锚","127 个独立测试片段","两条已知人工分使第三条的 MAE 由 1.518 降至 1.084。事后仅看两个已知分数就达到 1.076。"]],long=(2,))+
        paragraph(link("原生候选与训练控制","notes/native/native-decisions.md")+" · "+link("nuScenes 六场结果","results/nuscenes/development-decisions.json")+" · "+link("IDM 局部重算","notes/engine-incremental.md")+" · "+link("SMART 原生代码本","results/smart/token-bounds-summary.json")+" · "+link("独立人评盲验","notes/interface-waymo.md")))))
    secs.append(("design","独立验证",group("design","确认样本与评估单位",
        table(["数据","确认覆盖","回答的问题"],[
           ["HUGSIM","57 个重建，%d 条原始录制"%records["confirmation_recordings"],"新动作和六种未来干预下，跨动作共享相对同接口最强基线的增量。原始录制与本轮开发完全分离的子集有 38 个重建、36 条录制。"],
           ["nuPlan","4 城各 6 条，共 24 条未用录制","在同一真实交通入口下，区分同动作共享、跨动作共享与普通缓存。从中按初始密度抽取 12 段录制，加强局部计算对照。"],
           ["nuScenes","24 条独立真实相机录制","自然候选中到底有多少逐拍刚体碰撞差异，直接公开几何需要多少成本。"],
           ["NAVSIM","504 个新场景，36 条录制","额外监督能否胜过同预算、同先验学生，以及独立工程板选出的最强固定生成槽。"],
           ["SMART","12 条新录制，2 个随机抽样，1 和 4 秒","原生网络前向、早停、首块、有效缓存和运动代码本的实际效果。"]],long=(2,))+
        paragraph("每个数据源内使用同一轨迹、控制、终止时钟和分母。按完整录制或重建聚类计算区间。一个重建可以贡献很多标签，这些标签仍属于同一个统计单位。")+
        paragraph(link("实验方案","PLAN.md")+" · "+link("原始录制核查","inputs/hug/recording-classes.json")+" · "+link("nuPlan 预注册","notes/engine-protocol.md")+" · "+link("NAVSIM 决策口径","notes/navtest-contract.md")+" · "+link("两家族压力板","notes/cross-family-acquisition.md")))))
    if final is not None:
        formal_sections=[(s["id"],s["nav"],group(s["id"],s["title"],s["html"])) for s in final["sections"]]
        methods_and_example=[s for s in secs if s[0] in ("methods","menu","design")]
        secs=formal_sections+methods_and_example
    available=[("英文稿 PDF","paper/build/study.pdf"),("数学穷举交叉检查","results/decision-arithmetic.json"),
               ("下载记账","inputs/external-asset-ledger.json"),("公开计算池任务回执","monitor/pool-submissions"),
               ("云端实时状态查询脚本","src/cluster_snapshot.py"),("公开队列等待原始状态","monitor/foreground-01/STATE.json")]
    if (TASK/"reproduction/README.md").exists():available.append(("便携复现入口","reproduction/README.md"))
    if final is not None:
        available.extend([("投稿交付说明","delivery/README.md"),("英文稿源码包","delivery/manuscript-source.zip"),
                          ("可执行原生 nuPlan 复现","reproduction/native_nuplan/README.md"),
                          ("完整匿名数值补件","delivery/supplement.zip")])
    links=" · ".join(link(k,p) for k,p in available if (TASK/p).exists())
    secs.append(("appendix","复核材料",group("appendix","方法复核、来源与限制",
        '<details open><summary>复核入口</summary>'+paragraph(links)+'</details>'+
        '<details><summary>数据权限与解释范围</summary>'+paragraph("全部研究代码与新结果保存在本项目。团队公共模型、地图、影像和数据源按只读使用。下载按负载字节保守计数，包括代码仓库自带的一份模型副本，当前已登记 %.3f GB。受限单比特、富状态、公开人评各自有不同的观测条件和成本。"% (scope["dataset_or_model_bytes_accounted"]/1e9))+'</details>')))
    navhtml="".join(f'<a href="#{key}">{title}</a>' for key,title,_ in secs)
    style="""*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f6f5f0;color:#192726;font:16px/1.7 system-ui,'Noto Sans CJK SC',sans-serif}a{color:#20596a;text-underline-offset:3px}header{border-bottom:1px solid #c6c8bb;background:#eef0e9;padding:38px max(5vw,24px)}header div,.layout{max-width:1220px;margin:auto}.kicker{font-size:14px;color:#426466;font-weight:650}h1{font-size:clamp(28px,4vw,46px);font-weight:680;line-height:1.26;max-width:960px;letter-spacing:-.04em;margin:10px 0 16px}header p{max-width:900px;margin:0}.layout{display:grid;grid-template-columns:185px minmax(0,1fr);gap:38px;padding:24px 20px 56px}.sidebar{position:sticky;top:20px;align-self:start;border-left:2px solid #8a9c92;padding:0 0 0 15px}.sidebar a{display:block;padding:5px 0;text-decoration:none}.sidebar strong{display:block;margin-bottom:5px}section{scroll-margin-top:15px;border-bottom:1px solid #d7dbd0;padding:10px 0 25px}h2{font-weight:650;font-size:26px;line-height:1.4;margin:18px 0 10px}p{margin:8px 0 12px}figure{margin:15px 0}img{width:100%;display:block;background:white}figcaption{color:#4b5753;font-size:14px;margin-top:7px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;background:#fdfdfa;margin:11px 0}th,td{padding:9px 11px;border-bottom:1px solid #d5dbd1;vertical-align:middle}th{background:#e8ede6;color:#253d3b}.num{text-align:center}.text{text-align:left}td.text{min-width:155px}summary{cursor:pointer;font-weight:600}details{margin:12px 0}article{min-width:0}@media(max-width:760px){.layout{display:block}.sidebar{position:static;margin:0 0 18px}.sidebar a{display:inline-block;margin-right:16px}.num{min-width:80px}h2{font-size:23px}}@media print{.sidebar{display:none}.layout{display:block;padding:0}header{padding:0;background:white}section{break-inside:auto}body{background:white}}"""
    doc=('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>稀疏仿真反馈能否改善驾驶决策</title><style>'+style+
         '</style><header><div><span class="kicker">'+stage+'</span><h1>'+verdict+'</h1><p>'+summary+'</p></div></header>'+
         '<main class="layout"><nav class="sidebar" aria-label="目录"><strong>本报告</strong>'+navhtml+'</nav><article>'+
         "".join(s[2] for s in secs)+'</article></main></html>')
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/"index.html"
    path.write_text(doc)
    print(path,flush=True)


if __name__=="__main__":render()
