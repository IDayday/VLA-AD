"""Write the reviewer-verified Chinese stage handoff from current receipts."""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

T=Path(__file__).resolve().parents[1]


def read(p):return json.loads((T/p).read_bytes())


def main(final):
    snap=read("records/phase-close-dec4.json" if final else "runtime/paper-dual-20261204/working-snapshot.json")
    a=read("results/acceptance-dec4/complete.json");board=read("results/two-primary-scorecard/current.json")["models"]
    r=a["scores"];quota=snap["quota"];check=read("delivery/two-primary-reviewed/acceptance.json")
    trigger=datetime.fromisoformat(quota['utc']).astimezone(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    lines=["# Candidate4 阶段结果与接续","",f"北京时间 {snap['beijing'][:19].replace('T',' ')} 归档，剩余周额度 {quota['remaining']}%。"
           +(f"额度监控于北京时间 {trigger} 首次读到 45%。" if final else "这是运行中的阶段快照。"),"",
           "## 两项严格主指标与同一稿件的验收","",
           f"论文主模型固定为 G2 生成器和 seed 271011 的实际动作评分读出。同一预测 SHA 为 `{a['same_submitted_actions_sha256']}`。"
           +f"同一批 12,146 场原生重放得到 {r['v1']['value']:.4f} PDMS 与 {r['v2']['value']:.4f} 含跨帧舒适度的 ePDMS；严格门槛分别为93.0和90.7。"
           +"第二个固定种子为93.5174/91.1671。正式阈值采用委托人约定。","",
           "同一份 27 页稿件先获迭代评审 Accept，随后两个全新独立的 GPT-6.2 Astra Max 审稿人首次阅读均给出 Weak Accept。"
           +f"论文 SHA-256 为 `{check['manuscript_sha256']}`。独立解压 LaTeX 源文件重编后，各页可选文字和 96 DPI 像素均相同。","",
           "[评审版论文与附录](../delivery/two-primary-reviewed/manuscript.pdf) · [可重编的全部源文件](../delivery/two-primary-reviewed/manuscript-source.zip) · [同稿两次直接盲审](../delivery/two-primary-reviewed/acceptance.json) · [逐条回应与原始意见](../review/response-dec4.md) · [验收总回执](../results/acceptance-dec4/complete.json)","",
           "## 成绩来自什么改变","",
           "沿用已在 NAVTRAIN 微调的 Alpamayo 2 Edge G2 视觉语言骨干，在 72,075 个源场景拟合自己的64候选动作头，再对5,120场的当前学生动作逐条仿真。正式 NAVTEST 上，两个种子平均相对未重训打分头提高0.393 PDMS和0.150 ePDMS；仅把原生分所标注的轨迹由教师换成学生，本身提高0.071 [0.014,0.128]和0.111 [0.056,0.174]，按44源录制重采样。v1短日志分组区间下端为−0.001。"
           +"NavHard 的这两个混合读出为38.65和38.72，差−0.07，而原始评分头为41.55。","",
           "固定同一批候选，模拟器硬分从教师轨迹换到学生轨迹，在两个小面板生成器上使确认 ePDMS 提高5.47和3.48；相同操作换成软评分只提高0.48和0.37。只在两种原生协议均完全同分的命令间共同置换软标签，保留联合直方图。原教师分配在另外2,048场、32源录制上重复给出正增益，四项为1.55、1.73、1.61、1.47分。单轨部分另给出了衡量有限菜单比较何时排除所有高分最近邻的可执行证书与真实轨迹重放。","",
           "[可运行的主动作头与真实输入](../delivery/edge-g2-actual-action/README.md) · [正式三指标逐种子表](../delivery/edge-g2-actual-action/matched-execution.csv) · [较近教师轨迹的留出对照](../runtime/edge-own-support/factorial/nearest-heldout.json) · [新录制验证](../runtime/edge-tie-fresh/external/complete.json) · [物理证书与独立验证器](../results/physical-certificate-artifact/physical-witnesses-and-verifier.zip)","",
           "## 各策略与冻结稿之后的扩展","",
           "| 已冻结的具体模型 | NAVTEST PDMS | 单阶段 ePDMS | NavHard 双阶段 ePDMS | HUGSIM HD-Score |","| --- | ---: | ---: | ---: | ---: |"]
    chosen=[("Edge sft-g2 DrivoR s270991","同骨干单轨 DrivoR 强对照"),("Edge sft-g2 World winner-271011","原64候选头"),("G2 actual-action mixed critic","论文主模型"),("G2 scale base/nativeS-softS-l0","全A学生软分及原生分"),("G2 scale aux/six-components-l0","全A六分项辅助，B组选定"),("G2 scale aux/true-context-l0","全A教师隐状态辅助")]
    for name,title in chosen:
        if name not in board:continue
        s=board[name]["scores"]
        lines.append("| "+title+" | "+" | ".join([f"{s[k]:.4f}" if k in s else ("本模型未评" if k=="hugsim" else "待正式回执") for k in ("v1","v2","navhard","hugsim")])+" |")
    lines+=["","全量A两版独立标注9,225,600个当前物理行动收益。六分项辅助的B组选定权重通过同一预测交给两个官方评价器。真实教师隐状态相对置换状态的差为 +0.037 PDMS、−0.088 ePDMS，两个44录制区间均跨零。"
            +"冻结稿后，以相同5,120场、相同更新预算纯拟合软教师的两种子均分为93.278、91.188、41.587。论文主方法相对这个对照的分差是+0.364 [0.253,0.486]、+0.098 [−0.00023,0.215]和−2.935 [−4.122,−1.488]。","",
            "HUGSIM 全部436场上，主方法的 HD-Score 为0.18596，同容量且在教师动作上取原生回报的头为0.18796，原64候选头为0.18573，原生 G2 专家为0.34985。在分场景分解的−16.389个 HD 百分点中，路线完成率贡献−12.642，单场规划质量贡献−3.747。在逐位相同的首帧 VLM 特征上，主头相对原64候选头有108场改变了输出轨迹，另328场的轨迹逐位相同。较早的 ReCogDrive 单轨头在280场 NavSafe-∞ 上得到54.19，相对原配47.68提高6.51分，同容量对照为54.24，未通过双对照约定。AlpaSim普通指标使用原875场，旧单轨头为0.3464，原配为0.3758。","",
            "[最新逐模型严格计分卡](../results/two-primary-scorecard/current.json) · [冻结稿后的署时补充 PDF](../delivery/post-freeze-evaluations/additional_evaluations.pdf) · [完整中文报告](../../doc/work-output/1202-vla-action-head/index.html) · [HUGSIM 全量对照](../runtime/edge-hugsim/formal-v1/complete.json)","",
            "## DLC 与后续实验","",
            "两台授权节点各有16张 PPU。表中近期指标来自相同的云监控窗口，累计只计本项目可核对的科研运行整分钟。原生轨迹评分主要消耗CPU；GPU计算利用率的75%工作区期望应与真实云端读数核对。","",
            "| 节点 | 最近15分钟 GPU duty | 已有云读数/科研整分钟 | 科研整分钟平均 |","| --- | ---: | ---: | ---: |"]
    for n,s in snap["duty_summaries"].items():
        recent=s["same_last_15min"];c=s["scientific_full_minutes"]
        lines.append(f"| `{n}` | {recent['average_percent']:.1f}% | {c['minutes_with_cloud_value']}/{c['minutes_requested']} | {c['average_percent']:.1f}% |")
    lines+=["","快照时正在实际运行的公共任务如下。"]
    for n,jobs in snap["active_jobs"].items():
        lines+=["",f"- `{n}` 　"+("、".join("`"+j["id"]+"`" for j in jobs) or "当时没有已领取的 candidate4 作业。")]
    lines+=["","同5,120场的纯软教师与纯原生对照已完成两个完整 NAVTEST 协议和 NavHard。全源 Base 与六分项辅助评分头均已完成这三个协议。研究队列保留了同一生成器上三个优化种子的正式外测，以及在两套骨干上各自更换四个生成器种子的同教师单轨与多轨比较。训练输出、冻结权重、原生评分和配对表写回相应的 `runtime` 子目录，各项依照真实前序产物自动领取。","",
            "[已核验的实测输入与队列](../records/edge-cluster/edge-refit-controls-handoff.md) · [HUGSIM 的冻结和队列](../records/edge-cluster/hugsim-proposals-handoff.md) · [完整评分层种子复验](edge-scale-optimization-replication.md) · [完整生成器种子复验](edge-generator-seed-replication.md) · [下载登记](../records/download-ledger.json)"]
    if final:
        closing=read("records/edge-cluster/wind-down-submissions-dec4.json")
        lines+=["",f"本次触发时新登记 {len(closing['new_jobs'])} 项真实计算作业。两项复现实验共对应 {len(closing['all_followups'])} 个公共作业定义，包含此前已登记的训练与导出。", "", "[额度触发、逐节点在跑作业及证据散列](../records/phase-close-dec4.json) · [收尾时追加的作业定义](../records/edge-cluster/wind-down-submissions-dec4.json)"]
    (T/"research/phase-handoff-dec4.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--final",action="store_true");a=p.parse_args();main(a.final)
