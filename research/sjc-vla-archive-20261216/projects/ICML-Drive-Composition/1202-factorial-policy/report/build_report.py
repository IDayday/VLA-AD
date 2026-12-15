"""Publish the Chinese research report from accepted immutable result files."""
import html
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime,timedelta,timezone
root=Path(__file__).resolve().parents[1]
subprocess.run([sys.executable,"-B",str(root/"report/render_reviews.py")],check=True)
project=root.parent
dest=project/"doc/work-output/1202-factorial-policy/index.html"
rel="../../../"+root.name
def read(p):return json.loads((root/p).read_text())
def link(path,title):return f'<a href="{rel}/{html.escape(path)}">{html.escape(title)}</a>'
def table(headers,rows):
    head="".join("<th>"+html.escape(str(x))+"</th>" for x in headers)
    body="".join("<tr>"+"".join("<td>"+html.escape(str(x))+"</td>" for x in row)+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
def accepted(folder):
    p=root/folder/"acceptance.json"
    if not p.exists():return {}
    data=json.loads(p.read_text())
    if data.get("status")!="accepted":return {}
    return data.get("arm_metrics",data.get("cells",{}))
def score(dic,key):
    v=dic.get(key,{}).get("value")
    return "—" if v is None else f"{v:.2f}"
f1=read("results/analysis-main/summary.json")["session_cluster"]
v2=accepted("results/v2/dlc-qwen-test-20261122")
m=[["SFT 路径＋SFT 时序","aa"],["RL 路径＋SFT 时序","ext_ba"],["SFT 路径＋RL 时序","ext_ab"],["RL 路径＋RL 时序","bb"]]
factor=table(["实际执行的计划","v1 PDMS","v2 ePDMS","v2 两帧舒适性"],[[t,f'{100*f1["score."+k]["mean"]:.2f}',score(v2,k),f'{v2[k]["metric_values"]["two_frame_extended_comfort"]:.2f}'] for t,k in m])
cube_path=root/"results/analysis-main/offline-factorial-interactions.json"
if cube_path.is_file():
    cube=json.loads(cube_path.read_bytes())["score_points"]
    donors=["监督","强化"]
    code=("aa","aab","aba","ext_ab","ext_ba","bab","bba","bb")
    rows=[[donors[i//4],donors[(i//2)%2],donors[i%2],f'{cube["1"][k]["mean"]:.2f}',f'{cube["2"][k]["mean"]:.2f}'] for i,k in enumerate(code)]
    factor+='<details><summary>八种路径、行程、节奏组合与交互效应</summary>'+table(["路径来源","行程来源","节奏来源","PDMS","ePDMS"],rows)+'<p>在强化学习路径上，换入强化学习行程所带来的 ePDMS 变化，在采用监督节奏时为 +0.268 分，采用强化学习节奏时为 +0.158 分。两者的差是条件交互 −0.109 [−0.245, 0.022] 分。五秒路径能覆盖更多查询。只看四秒内能覆盖全部四格且满足邻帧要求的 9,381 个观测，交互为 −0.131 [−0.279, 0.026] 分。'+link("results/analysis-main/offline-factorial-interactions.json","完整交互与配对区间")+'</p></details>'
pol=dict()
for name in ["clock","projection"]:
    for split,ver in [("test",1),("test",2),("navhard",2)]:
        pol.setdefault((split,ver),{}).update(accepted(f"results/projection/{name}-v{ver}-{split}"))
choices=[("原 SFT","aa"),("原 RL","bb"),("保留 RL 路径，用当前车速约束三次时间曲线","anchored"),("保留 RL 路径，自由拟合三次时间曲线","free_clock"),("保留 RL 路径，二次时间曲线","constant_accel"),("保留 RL 路径，匀速前进","uniform"),("只平滑 RL 段速度","retime"),("只平滑 RL 位置","posavg"),("投影两头的差值","low"),("仅用差值中其余部分","high"),("直接拟合 RL 位姿","rlsmooth"),("两条轨迹逐点中点","mid")]
policy=table(["策略","NAVTEST PDMS","NAVTEST ePDMS","NAVHARD 两阶段 ePDMS"],[[a,*[score(pol[w],k) for w in [("test",1),("test",2),("navhard",2)]]] for a,k in choices if k in pol["test",1]])
extra=lambda name:(root/"report"/(name+".html")).read_text() if (root/"report"/(name+".html")).exists() else ""
util=read("results/infrastructure/scientific-utilization.json")
u=util["overall"]
stamp=datetime.fromisoformat(util["snapshot_utc"]).astimezone(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M")
infra=f'<details><summary>科研计算、监控覆盖与节点使用</summary><p>截至北京时间 {stamp}，本项目的 DLC 科研作业累计分配 {u["allocated_gpu_hours"]:.2f} PPU·小时。剔除空闲填充、任务间隔和跨边界的监控分钟后，有 {u["isolated_coverage_pct"]:.1f}% 的科研占卡时间被完整分钟覆盖，按 PPU 秒加权的平均利用率为 {u["isolated_mean_pct"]:.1f}%。DSW 双 actor 密度冒烟虽然提高吞吐，同一控制问题却在墙钟时限下停在不同的迭代点，因此正式闭环采用每卡一个 actor。数值中的场景差异和控制器执行差异已分别记录。</p><p>'+link("results/infrastructure/task-ledger.tsv","任务台账（含失败与重试）")+' · '+link("results/infrastructure/scientific-utilization.json","科研 GPU 时间与分钟监控")+' · '+link("notes/infra-audit.md","设备与口径")+'</p></details>'
fields={
"LINKS":(link("delivery/manuscript.pdf","匿名论文及附录") if (root/"delivery/manuscript.pdf").exists() else link("delivery/checkpoint-manuscript.pdf","阶段匿名稿及附录") if (root/"delivery/checkpoint-manuscript.pdf").exists() else link("paper/build/manuscript.pdf","当前匿名论文及附录"))+" · "+link("delivery/replication/README.md","复现数据与代码") + (" · "+link("delivery/anonymous-replication.zip","下载归档复现包") if (root/"delivery/anonymous-replication.zip").exists() else ""),
"SUMMARY":'<div class="highlight"><p><b>同一个 RL 驾驶头在 v1 上加分、在 v2 上减分，其中时序变化带来的分数从 +0.72 变为 −4.83。</b> 只替换行驶时序、保留 RL 路径和总行程后，Qwen 在 NAVTEST 上取得 90.39 PDMS 与 89.97 ePDMS。相对原 RL，前者下降 0.11 分，后者上升 5.09 分。</p></div>'+extra("summary"),
"FACTOR":factor,"POLICIES":policy+'<p>各方法都保留单轨迹提交。带初速约束的时钟在 v2 上比简单段速度平滑高 0.69 分，按会话聚类的 95% 区间为 [0.54, 0.83]。与自由初速三次曲线相比，差异只有 0.06 分，区间 [−0.04, 0.17]；当前证据支持限制时序形状，对初速约束本身的额外收益尚不确定。</p>'+extra("policies"),
"TRANSFER":extra("transfer")+extra("hug-table")+extra("public-final")+extra("hug-final")+extra("controller-final"),"REVIEWS":extra("reviews"),
"AUDIT":'<details><summary>设计、逐场景证据与复算入口</summary><ul>'+''.join('<li>'+link(p,t)+'</li>' for p,t in [
("PLAN.md","分阶段实验方案与原始假设"),("notes/nearest-work.md","最接近的公开工作与贡献边界"),("notes/projection-contract.md","位姿投影的事前判据"),("notes/clock-contract.md","仅改时钟的验证判据"),("results/analysis-main/scene-metrics.csv.gz","主种子完整逐场景分数"),("results/analysis-main/summary.json","会话级不确定性和支持域"),("results/v2/dlc-qwen-test-20261122/acceptance.json","v2 重评分与两条原轨迹回放对齐"),("results/projection/clock-v2-test/clock-summary.json","时钟策略和各对照差值"),("results/clock-transition-audit.json","安全门限得失数"),("results/replay-check/acceptance.json","便携复现包逐项验收"),("logs/infra/preflight.json","设备与限定节点回执")])+'</ul></details>'+extra("audit")+infra,
"TASK":rel}
s=(root/"report/index.template.html").read_text()
for k,v in fields.items():s=s.replace("@@"+k+"@@",v)
dest.write_text(s)
