"""Generate the Chinese research report from verified experiment receipts."""
import argparse
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
from report_renewal import renewal_section
from report_calibrated_edge import primary_summary, calibrated_section
from report_extended_edge import extra_section
from report_evening import evening
from report_results import policy_section, geometry_section, refinement_section, native_certificates, formal_section, ranking_cost_section, heldout_action_section, tail_section, qwen_section, cross_menu_section, auxiliary_section, smooth_and_local_section, conditional_section, full_first_section, phase_section, table

TASK = Path(__file__).resolve().parents[1]
REPORT = TASK.parent/'doc/work-output/1202-vla-action-head'

def data(p):return json.loads((TASK/p).read_text())
def link(label, path):
    ref=os.path.relpath(TASK/path,REPORT)
    return f'<a href="{escape(ref,quote=True)}">{escape(label)}</a>'


def navsafe_ungated_status():
    from edge_evening.transfer_new import digest, read

    root=TASK/'runtime/edge-external/navsafe/ungated'
    source=root/'freeze.json'
    full=root/'matched-full/complete.json'
    if full.is_file():
        current=read(full)
        if (current['status']!='UNGATED_NAVSAFE_ORIGINAL_NATIVE_MATCHED' or current['scope']!='full'
                or current['scenes']!=280 or not 0<current['main']['scored']<=280
                or current['scene_score_sha256']!=digest(full.with_name('paired-scenes.csv'))):
            raise ValueError('Unverified full ungated NavSafe score')
        scored=current['main']['scored']
        coverage='280/280' if scored==280 else f'280 场执行，{scored} 场可计分'
        return f'{current["main"]["score"]:.2f} · {coverage}', full
    if not source.is_file():
        return '等待登记', None
    source_sha=digest(source); roster={r['token'] for r in read(source)['rows']}; arm='local-same-epsilon-ungated'
    seen=set()
    batch_names=('paired-gate-v1',*(f'balanced-shard-{i:02}-v1' for i in range(4)))
    for batch in batch_names:
        for p in (root/batch/'episodes').glob(f'*/{arm}/accepted.json'):
            r=read(p); token=r['token']
            if (token not in roster or token in seen or r['arm']!=arm or r['freeze_sha256']!=source_sha
                    or r['state'] not in ('SCORED','UNSCORABLE_EVENT_NOT_MET')):
                raise ValueError('Ungated progress is not from the frozen real NavSafe episodes')
            seen.add(token)
    gate=root/'matched-gate/complete.json'
    if len(roster)!=280:
        raise ValueError('Unexpected NavSafe ungated roster')
    if gate.is_file():
        return f'{len(seen)}/280 已验收 · 待正式总分', gate
    return f'{len(seen)}/280 已验收 · 16 卡工程门', root/'schedule.json'


def current_overview(current, nominee):
    from edge_evening.target_selection_tables import report as target_report
    from edge_evening.transfer_followup_tables import paired_report, report as transfer_followup
    from edge_evening.reference_transfer import html as reference_comparison
    ungated='same-epsilon-ungated'; official='local-'+ungated
    raw=current['hug']['scores']
    new=current['navsafe_paired_new']; expert=current['navsafe_expert']
    status, receipt=navsafe_ungated_status()
    choices=(('源 B 冻结有门','源 B 全录制提名，先于首次正式 v2',current['pdms'][nominee],current['epdms'][nominee],raw['local-nominee']['hdscore']),
             ('固定无门对照','首轮 v2 后登记，完整 TUNE 复验再测 HUG',current['controls'][('TEST','v1')][ungated]['value'],
              current['controls'][('TEST','v2')][ungated]['value'],raw[official]['hdscore']))
    rows=[[name,source,f'{v1:.3f}',f'{v2:.3f}',f'{hd:.4f}'] for name,source,v1,v2,hd in choices]
    paired=table(['冻结读出','提名与验证顺序','NAVTEST PDMS','NAVTEST ePDMS','闭环 HUGSIM HD'],rows)
    nav_rows=[['原生 G2 专家',f'{expert["score"]:.2f} · 280/280' if expert else '待全量'],
              ['源 B 冻结有门',f'{new["scores"][nominee]:.2f} · 280/280' if new else '待全量'],
              ['固定无门对照',link(status,receipt.relative_to(TASK)) if receipt else escape(status)]]
    from hashlib import file_digest
    later = [
        ("原阶段 v2 单列、1/2 插值","registered-transfer/target-v2-e80-a50","target-v2-e80-a50"),
        ("GTRS 蒸馏参考、1/5 插值","gtrs-final-eligible","gtrs-joint-a20")]
    for name, directory, arm in later:
        stage = TASK / "runtime/edge-external/navsafe" / directory / "matched-full"
        if (stage / "complete.json").is_file():
            with (stage / "paired-scenes.csv").open("rb") as csv_stream:
                native = json.loads((stage / "complete.json").read_bytes())
                if (native["scored"],native["main"],native["csv"]) != (280,arm,file_digest(csv_stream,"sha256").hexdigest()):
                    raise ValueError("The NavSafe receipt and episode ledger disagree")
            nav_rows.append([name, f"{native['ds']:.3f} · 280/280 · " + link("同场对照", (stage / "complete.json").relative_to(TASK))])
    nav=table(['NavSafe-∞ 同场景闭环','Driving Score 与验收状态'],nav_rows)
    refs=(('本轮固定送审 PDF','delivery/ab-transfer-review-dec06/manuscript.pdf'),('两份直接盲审原文及核验','delivery/ab-transfer-review-dec06/acceptance.json'),('本稿 A/B 权重与推理','delivery/edge-g2-ab-transfer/README.md'),('原盲审 PDF','delivery/two-primary-reviewed/manuscript.pdf'),
          ('有门运行包','delivery/edge-g2-94-92/README.md'),('无门运行包','delivery/edge-g2-ungated/README.md'))
    previous = "<details><summary>源开发、单列和 GTRS 蒸馏读出的实跑对照</summary>"+paired+nav+"</details>"
    return paired_report(table, link)+previous+target_report(table, link)+transfer_followup(table, link)+reference_comparison(link)+'<p class="entry-links">'+' · '.join(link(label,file) for label,file in refs)+'</p>'


def figure(values):
    cache=TASK/'runtime'/'report-matplotlib';cache.mkdir(parents=True,exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=[('random_ids','v1'),('random_ids','v2'),('geometric_tail','v1'),('geometric_tail','v2')]
    fig,ax=plt.subplots(figsize=(8.0,3.35),layout='constrained');ax.axvline(50,color='#b4c1bc',linestyle='--',lw=1)
    for y,(subset,protocol) in enumerate(groups):
        r=values[f'{subset}_{protocol}_all'];x=[100*r['fit_reversal_accuracy'],100*r['demo_reversal_accuracy']];ax.plot(x,[y,y],color='#c1cec7',lw=2,zorder=0)
        for val,colour,marker in zip(x,['#077661','#bd582f'],['o','D']):ax.scatter(val,y,s=56,color=colour,marker=marker)
    ax.scatter([],[],s=52,color='#077661',label='Local fit to simulator labels');ax.scatter([],[],s=46,color='#bd582f',marker='D',label='Logged trajectory displacement')
    ax.set_yticks(range(4),['Held-out IDs · v1','Held-out IDs · v2','Held-out direction · v1','Held-out direction · v2']);ax.invert_yaxis();ax.set_xlim(45,88);ax.set_ylim(3.55,-.55);ax.set_xlabel('Correct direction on preference reversals (%)');ax.grid(axis='x',alpha=.14);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.legend(loc='upper center',bbox_to_anchor=(.48,1.27),ncol=2,frameon=False,fontsize=9);fig.savefig(REPORT/'direction.svg',bbox_inches='tight');plt.close(fig)

def main(reuse_figures=False):
    REPORT.mkdir(parents=True,exist_ok=True)
    g=data('results/clean-geometry/summary.json');audit=data('results/train-reversal-audit.json');cl=data('results/clean-labels/complete.json')
    if reuse_figures:
        if not (REPORT/'direction.svg').is_file():
            raise FileNotFoundError('Run initial figure generation before reusing the report figure')
    else:
        figure(g)
    primary='单次输出轨迹的动作头正在进行同预算对照。当前可复核的发现来自 TRAIN 的真实仿真反馈。'
    status_path=TASK/'results/report-status.json'
    if status_path.exists():primary=data('results/report-status.json')['summary']
    primary=primary_summary() or primary
    overview=''
    author_version=TASK/'delivery/reading-draft-v2/version.json'
    if author_version.is_file() and data('delivery/reading-draft-v2/version.json').get('headline_prediction_sha256'):
        from edge_evening.local_readout_tables import NOMINEE,evidence
        current=evidence()
        overview=current_overview(current,NOMINEE)
        primary=('两套读出共享骨干和评分权重。NAVTEST 两协议各自读取同一策略的完整预测。'
                 'HUGSIM 使用同一航向修正版控制器，在 436 场内各自运行闭环。')
    if (TASK/'delivery/ab-closed-draft-dec06/source-verification.json').is_file():
        from edge_closed_paper.report import section as closed_section
        overview=closed_section(link)+'<details><summary>六生成器之前的提名、探索与逐项对照</summary>'+overview+'</details>'
        primary='各套模型已分别用在线 CPU 演员重出全部 NAVTEST 发令并接受独立原生评分；两个协议均在 12,146 个场景上验收。'
    history=calibrated_section(link)
    if overview:
        history='<details><summary>早期校准头与两种子完整历史</summary>'+history+'</details>'
    rows=''
    for k,n in [('random_ids','局部范围内随机留出动作'),('geometric_tail','沿随机几何方向留出半边动作')]:
        for version in ('v1','v2'):
            r=g[f'{k}_{version}_all'];rows+=f'<tr><td>{n}</td><td>{version}</td><td>{r["reversal"]:,}</td><td>{r["fit_reversal_accuracy"]*100:.2f}%</td><td>{r["demo_reversal_accuracy"]*100:.2f}%</td></tr>'
    times=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f4f6f3;color:#192a25;font:16px/1.72 system-ui,"Noto Sans CJK SC",sans-serif}.layout{display:grid;grid-template-columns:225px minmax(0,900px);max-width:1220px;margin:auto;gap:42px;padding:38px 25px 70px}nav{position:sticky;top:36px;align-self:start;border-left:2px solid #0e745e;padding:6px 16px}nav strong{display:block;margin-bottom:11px}nav a{display:block;margin:6px 0;font-size:14px}a{color:#086a58;text-underline-offset:3px}article{min-width:0}header{border-bottom:1px solid #b7c7bd;padding-bottom:18px}h1{font:650 clamp(30px,4vw,46px)/1.25 system-ui;margin:.25em 0 .4em;letter-spacing:-.035em}h2{font-size:25px;line-height:1.35;margin:34px 0 14px}h3{font-size:18px}p{margin:.55em 0 .85em}.meta,figcaption{color:#52655c;font-size:14px}.intro{font-size:18px}.result{padding:11px 19px;background:#e6f1e9;border-left:4px solid #0d7b5b}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}thead{background:#e0e7e0}th,td{padding:9px 12px;border-bottom:1px solid #d3ddd5;text-align:center}td:first-child,th:first-child{text-align:left}figure{margin:18px 0;background:white;padding:16px;border:1px solid #d9e4da}figure img{width:100%}details{margin:12px 0;padding:10px 14px;border:1px solid #d0dbd3;background:#fafcf9}summary{font-weight:650;cursor:pointer}code{font-family:monospace;font-size:.93em}ul{padding-left:1.4em}@media(max-width:800px){.layout{display:block;padding:14px 16px 50px}nav{position:static;display:flex;gap:14px;overflow:auto;white-space:nowrap}nav strong{display:none}th,td{padding:7px}h1{margin-top:.6em}}'''
    metrics=data('records/features_dlc_16_audit.json');effective=audit['means']
    more=renewal_section(link)+formal_section(link)+qwen_section(link)+full_first_section(link)+tail_section(link)+auxiliary_section(link)+conditional_section(link)+refinement_section(link)+policy_section(link)
    more += '<details><summary>12 月 3 日额度触发时的队列快照</summary>' + phase_section(link) + '</details>'
    main_geometry=ranking_cost_section(link)+smooth_and_local_section(link)+heldout_action_section(link)+cross_menu_section(link)+geometry_section(link)+native_certificates(link)
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>仿真分数能否指导驾驶模型选出实际要执行的轨迹</title><style>{css}</style><div class="layout"><nav aria-label="研究目录"><strong>研究目录</strong><a href="#finding">当前结论</a><a href="#evening">历史版本与复验</a><a href="#actual-action-results">Edge 动作头与两项主指标</a><a href="#policy">正式策略与开发对照</a><a href="#certificates">偏好可行性与真实执行</a><a href="#mechanism">动作头与训练信号</a><a href="#evidence">真实反转与外推</a><a href="#repro">来源与复核</a></nav><article><header><div class="meta">ICML 2027 候选研究 · 阶段报告 · {times}</div><h1>仿真分数能否指导驾驶模型选出实际要执行的轨迹</h1><p class="intro">同一个场景里可以给数十至数千条动作打分，车最终只执行一条。我们用原生仿真检查，比较所有动作的优劣能否指导现有驾驶 VLM 的新动作头。</p></header>
<section id="finding"><h2>当前结论</h2>{overview}<p class="result">{escape(primary)}</p>{history}<figure><img src="preference-and-execution.svg" alt="随着库内动作增多，全部偏好不相容的场景增多；不同库内近邻分与实际输出仍有数点误差"><figcaption>左图来自 2,048 个 TRAIN 场景的可行性证书；右图来自 512 个独立 TUNE 场景的实际执行。区间按源录制重采样，左右图回答不同问题。</figcaption></figure><p>在自建的 256 条动作库中，2,048 对独立行程场景各自接受同一组 64 条动作。用一部分动作拟合局部效用变化，对留出动作的反转方向，v1 与 v2 的正确率均约 78%。整段动作方向被留出时，两版正确率降至 59% 和 56%，低于直接使用两条记录示范的位移方向。</p></section>
{evening(link)}<section id="policy"><h2>正式策略与开发对照</h2>{extra_section(link)}{more}</section>
<section id="certificates"><h2>偏好可行性与真实执行</h2>{main_geometry}</section>
<section id="mechanism"><h2>动作头与训练信号</h2><figure><img src="two-good-commands.svg" alt="两边动作收益为一，中间动作收益为零；同时拟合两对偏好会把最优输出放在中间"><figcaption>一维说明。三个可选命令位于 −1、0、1。两端实际收益同为 1，中间为 0。即使每个比较都涉及一个最高分命令，同时拟合这两条比较的平均光滑损失仍在 0 处唯一最小；按合格集合只比较最近的合格项与不合格项，则输出可向任意一侧移动。阴影内最近的动作收益为零，两个边界存在并列。</figcaption></figure><p>冻结代表用单幅前视图、四个可见自车状态及导航输入，预测未来八步的纵向加速度和曲率。积分得到四秒的后轴位姿，控制器执行这条轨迹。候选库用于训练监督。每次训练从库中采样同一组动作，将其按仿真分数由低到高划成多个集合。在每一层，比较模型预测与最近合格动作、最近不合格动作之间的距离。收益跳幅或等秩权重决定每层的影响。</p><p>同预算主要对照只保留距最高分 0.10 以内的一层，其余传感输入、头结构、基础训练、优化预算与场景和动作曝光逐种子对应。原始 IL 另行走发布的扩散头。前期还检验过跨行程的偏好反转，完整开发集上的等难度对照没有支持其独特增益。这些结果保留在下节。{link('动作头训练配方','research/level-contract.md')} · {link('独立性核查','research/independence.md')}</p></section>
<section id="evidence"><h2>真实反转与外推</h2><p>先用公开训练分项筛查匹配是否可行。在 2,048 对训练场景中，车速绝对差平均 {effective['speed_gap_m_s']:.3f} m/s，偏航角速率绝对差平均 {effective['yaw_rate_gap_rad_s']:.4f} rad/s。每对各采 256 个动作对，两端分差均达到 0.15 且符号相反的比例为 {100*effective['material_reversal_fraction']:.2f}%。下表改用独立拟合的真实专家动作库和逐轨官方评分。</p><figure><img src="matched-example.jpg" alt="两条独立 TRAIN 行程实际前视相机图像、同一对动作及两次原生打分"><figcaption>两次行程的初始速度分别约 7.9 和 8.1 米/秒，导航指令相同。同一对轨迹在左侧场景的 v1 得分为 100 和 0，右侧为 0 和 100。根据分差从 1,038 个合格配对中选排名中位的例子。{link("图像、动作与原生分数","records/train-illustration.json")}</figcaption></figure><figure><img src="direction.svg" alt="局部随机留出和几何方向留出时，仿真标签拟合与记录示范在v1、v2上的反转方向预测正确率"><figcaption>训练场景内的方向预测。拟合只读各场景对的一半动作。标为“记录示范”的点直接使用两个真实未来轨迹之差，属于训练侧对照。</figcaption></figure><div class="scroll"><table><thead><tr><th>动作留出方式</th><th>协议</th><th>显著反转比较数</th><th>局部拟合</th><th>记录示范</th></tr></thead><tbody>{rows}</tbody></table></div><p class="meta">分母是相同场景对内枚举的动作比较，比较之间相关。另保存行程完全不重叠的子集。{link('逐场景对统计','results/clean-geometry/pairs.csv')} · {link('完整表','results/clean-geometry/summary.json')}</p></section>

<section id="repro"><h2>来源与复核</h2><details><summary>动作、标签与评分版本</summary><p>自建动作库只从 TRAIN 选取，TUNE 按录制行程隔离。各协议评分 4,096 个 TRAIN 与 512 个 TUNE 场景，每场 64 条轨迹，共 294,912 条。每个协议 9,408 次单轨核验及 192 次重复回放的分项最大差均为 0。{link('自建库输入','manifests/score-clean-4096-512/complete.json')} · {link('执行回执','results/clean-labels/complete.json')}</p><p>公开 v1 缓存与 v2 分项共享同一词表。v2 发布分项缺少相邻帧 EC，其重构代理与正式版本评分存在差异。完整成绩使用各自官方协议。{link('公开缓存和评分器来源','research/scoring.md')}</p></details><details><summary>模型输入、硬件与研究记录</summary><p>DSW 单卡与 DLC 16 卡均为 PPU-ZW810E。已实测每卡两个提取进程的输出与单进程一致。原始 VLM 视觉前缀另有同图换导航、换历史与置换图像的核验。{link('16 卡小样本','records/features_dlc_16_audit.json')} · {link('原始隐藏状态的输入核查','records/raw_vlm_gpu_causal_gate.json')}</p><p>{link('匿名论文工作稿（含附录）','paper/build/manuscript.pdf')} · {link('逐项复核入口','research/reproduction.md')} · {link('研究计划','PLAN.md')} · {link('运行记录','WORK_LOG.md')} · {link('相关工作','research/literature.md')} · {link('评分代码','src/score_navsim.py')} · {link('连续动作头','src/direct_actor.py')}</p></details></section></article></div></html>'''
    (REPORT/'index.html').write_text(html)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-figures',action='store_true',help='Reuse the verified, unchanged geometric chart')
    main(reuse_figures=parser.parse_args().reuse_figures)
