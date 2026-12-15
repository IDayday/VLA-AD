"""Current Edge policy, matched treatment and manuscript evidence for the Chinese report."""
from report_results import ROOT,read,table

TEST="runtime/edge-full-support/evaluation/TEST/paired-controls.json"
HARD="runtime/edge-full-support/evaluation/NAVHARD/paired-controls.json"
BOARD="results/two-primary-scorecard/current.json"


def primary_summary():
    if not (ROOT/TEST).is_file():return None
    blocks=read(TEST)["protocols"]
    v1,v2=(blocks[v]["by_seed"]["native-soft-mix"]["271011"]["score"] for v in ("v1","v2"))
    return (f"冻结的 Alpamayo 2 Edge 动作头在同一批 12,146 场景和同一组实际输出上取得 {v1:.2f} PDMS、"
            f"{v2:.2f} 含跨帧舒适度的 ePDMS，同时达到本研究约定的 93.0 和 90.7 两条严格门槛。"
            "小面板证明标签对应哪条物理轨迹会改变决策，正式基准上的收益小于小面板上的纯原生监督差距。")


def calibrated_section(link):
    if not (ROOT/TEST).is_file():return ""
    cohorts=[(TEST,"NAVTEST","score")]
    if (ROOT/HARD).is_file():cohorts.append((HARD,"NavHard","value"))
    rows=[]
    for file,split,key in cohorts:
        result=read(file)
        for protocol in ("v1","v2","navhard"):
            if protocol not in result["protocols"]:continue
            block=result["protocols"][protocol]
            for method,label in (("original","原64候选头"),("teacher-native-soft-mix","原生标签来自教师轨迹"),
                                 ("native-soft-mix","原生标签来自学生实际轨迹")):
                seeds=block["by_seed"][method]
                rows.append([link(split+" "+protocol,file),label,f'{seeds["271011"][key]:.3f}',f'{seeds["271012"][key]:.3f}',
                             f'{block["means"][method][key]:.3f}'])
    pieces=['<h3 id="actual-action-results">把原生评分对准当前将要执行的动作</h3>',
            '<p>先用 72,075 个源场景训练 64 候选生成器，再用其中 5,120 场回放它实际提出的轨迹。两个评分头的软教师、容量、初权重、训练批次及混合比例相同。更换原生回报对应的物理轨迹，是两个重新训练的评分头之间的唯一干预。两个协议始终执行同一条轨迹。</p>',
            table(["正式基准","评分训练","固定首种子 271011","种子 271012","两种子均分"],rows)]
    base=read(TEST)["protocols"]
    contrasts=[]
    for v in ("v1","v2"):
        for arm,title in (("original","相对原评分头"),("teacher-native-soft-mix","相对同训练、同容量的教师轨迹标注")):
            t=base[v]["contrasts"][arm];c=t["intervals"]["source_recordings"]["ci95"]["score"]
            contrasts.append([v,title,f'{t["delta_pp"]["score"]:+.3f}',f'[{c[0]:+.3f}, {c[1]:+.3f}]'])
    pieces.extend([table(["协议","学生轨迹标注的参照","分差","44 源录制配对 95% 区间"],contrasts),
        '<p>两版 NAVTEST 共享场景。以上分数按项目的预设门槛计入两个主指标。'
        'v1 若按 136 个较短日志片段聚类，严格匹配的分差区间下端略低于零。'
        +link('同权重跨协议成绩及不确定性',BOARD)+' · '+link('冻结权重与选轨规则','runtime/edge-full-support/design/freeze.json')+' · '+link('生成、评分及优化器设置','research/edge-full-support-calibration.md')+'</p>'])
    ties="runtime/edge-native-joint-ties/confirm.json"
    if (ROOT/ties).is_file():
        results=read(ties)["results"];tab=[]
        for bone in ("release","sft-g2"):
            for v in ("v1","v2"):
                x=results[v][bone]["teacher_minus_permuted_pairs"];low,high=x["ci95"]
                tab.append([bone,v,f'{x["mean_pp"]:+.2f}',f'[{low:+.2f}, {high:+.2f}]'])
        pieces+=['<h4>教师分数在原生同分的动作间携带什么信息</h4>',
            '<p>将两个协议的软目标一起置换，只动在两套原生评价中都完全同分的动作。每个场景的两列目标联合分布、两协议间配合和原生非并列顺序都得到保留。重新训练后在原确认面板 1,536 场、23 个录制配对，教师原来的槽位分配表现更好。该机制是在看过较早对照后提出。</p>',
            table(["骨干","协议","保留教师对动作身份的分配所得分差","95% 区间"],tab),
            '<p>'+link('双协议严格同分的配对回执',ties)+' · '+link('两列分别置换及组均值控制','runtime/edge-native-ties/confirm/complete.json')+' · '+link('录制隔离的补充检验登记','research/edge-tie-fresh-recordings.md')+'</p>']
    fresh="runtime/edge-tie-fresh/external/complete.json"
    if (ROOT/fresh).is_file():
        x=read(fresh);table_rows=[]
        for v,block in x["results"].items():
            for b,data in block.items():
                lo,hi=data["recording_ci95"];table_rows.append([b,v,f'{data["teacher_minus_permuted"]:+.2f}',f'[{lo:+.2f}, {hi:+.2f}]'])
        pieces+=['<h4>在另一批录制上验证并列机制</h4><p>冻结全部 8 个评分头后，另取 32 个源录制的 2,048 个场景。该区此前用于其他模型开发，未参与这 8 个读出的拟合或选择。</p>',
                 table(["骨干","协议","教师分配相对置换的分差","32录制区间"],table_rows),'<p>'+link("独立冻结后的新场景原生回执",fresh)+'</p>']
    verified="delivery/two-primary-reviewed/acceptance.json"
    if (ROOT/verified).is_file():
        review=read(verified)["verdicts"]
        pieces+=['<h3>两项正式成绩所在版本的同稿盲审</h3><p>修订评审 '+review["iteration"]["recommendation"]
                 +'，两位新评审首读分别为 '+review["blind-a"]["recommendation"]+' 和 '+review["blind-b"]["recommendation"]
                 +'。'+link("完整匿名论文与附录","delivery/two-primary-reviewed/manuscript.pdf")+' · '
                 +link("可重编译的 LaTeX 源码","delivery/two-primary-reviewed/manuscript-source.zip")+' · '+link("同稿独立评审回执",verified)+'</p>']
    return "".join(pieces)
