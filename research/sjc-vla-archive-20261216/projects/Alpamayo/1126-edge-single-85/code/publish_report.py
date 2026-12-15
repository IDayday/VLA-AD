"""Publish the current scientific receipts into one stand-alone, Chinese research report."""
import html
import os
from pathlib import Path
from datetime import datetime, timezone
from checkpoint import TASK, checked, read, digest

VERSION = 'v008-original-residual'
D = TASK/'records'/VERSION
PUB = TASK.parent/'doc/work-output'/TASK.name
PUB.mkdir(parents=True, exist_ok=True)
NAV = TASK.parent/'doc/work-output/1126-navsim-adaptation/report.html'

def link(path,label):
    if isinstance(path, Path):
        assert path.exists(), path
        path=os.path.relpath(path,PUB)
    return f'<a href="{html.escape(path,quote=True)}">{html.escape(label)}</a>'

def table(header,rows):
    headers=''.join('<th>'+s+'</th>' for s in header)
    body=''.join('<tr>'+''.join('<td>'+s+'</td>' for s in row)+'</tr>' for row in rows)
    return f'<div class="table"><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>'

def pair(a,b):
    return f'{a:.2f} / {b:.2f}'

def report():
    if (TASK/'records/native-contract/CONTRACT.json').exists():
        from native_report import main as render_native
        return render_native()
    t=read(TASK/'records/v007-wide-residual/transfer/ACCEPTED.json')['results']
    a=read(TASK/'records/v000-reference/full-statistics.json')
    root=TASK/'records'
    comparisons=sorted(root.glob('v*/fulltest/comparison.json'),key=lambda f:read(f.parent/'FREEZE.json')['utc'])
    full=comparisons[-1] if comparisons else D/'fulltest/comparison.json'
    latest=full.parent.parent.name
    short=latest.split('-')[0]
    parity=D/'direct/dlc-parity.json' if latest==VERSION else full.parent/'direct16.json'
    scores=read(full)['metrics'] if full.exists() else None
    supplement=root/'v016-visual-axles/fulltest/VS_V010.json'
    parent_comparison=read(supplement) if supplement.exists() else None
    confirmed=all((D/f'confirm768/v{v}.json').exists() for v in (1,2))
    conf=[read(D/f'confirm768/v{v}.json') for v in (1,2)] if confirmed else []
    original=[t['original'][v] for v in ('1','2')]
    rows=[['完整 NAVTEST · 第一批原视野','12,146 × 3',*[f'{a[v]["full"]["old"]:.2f}' for v in ('1','2')]],
          ['完整 NAVTEST · v000 合成前广角','12,146 × 3',*[f'{a[v]["full"]["new"]:.2f}' for v in ('1','2')]],
          ['TUNE 原视野 · 校准前 → v008','96 × 1',*[f'{s["old"]:.2f} → {s["new"]:.2f}' for s in original]]]
    if confirmed:
        rows.append(['独立 TRAIN 留出 · 校准前 → v008','768 × 3',*[f'{s["original"]:.2f} → {s["score"]:.2f}' for s in conf]])
    for f in comparisons:
        values=read(f)['metrics'];version=f.parent.parent.name
        rows.append(['完整 NAVTEST · '+link(f,version),'12,146 × 3',*[f'<b>{values[v]["overall"]["calibrated"]:.2f}</b>' for v in ('1','2')]])
    if scores:
        numbers=pair(*(scores[v]['overall']['calibrated'] for v in ('1','2')))
        h=f'{short} 全量单轨迹 {numbers}'
        lead='两项完整测试均超过 85 分。' if read(full)['both_scores_above_85'] else '全量结果已出，双指标目标尚待达成。'
        lead=f'{latest}。'+lead
        lead += ' 16 卡端到端轨迹已复核。' if parity.exists() else ' 16 卡端到端复核待验收。'
    else:
        h='单轨迹校准在开发集超过 85 分'
        lead='原图方案经训练侧轻量校准后，在 96 个 TUNE 日志上取得 87.65 PDMS 和 86.20 ePDMS。完整 NAVTEST 的新策略分数仍待验收。'
    if parent_comparison and latest=='v016-visual-axles':
        paired=parent_comparison['metrics']
        h=f'v016 全量补测 {numbers}'
        lead=f'完整 NAVTEST 的 12,146 个场景中，v016 相对 v010 的 PDMS 变化 {paired["1"]["delta"]:+.2f} 分，ePDMS 变化 {paired["2"]["delta"]:+.2f} 分。每个场景与种子只提交一条轨迹。'
    blocks=[]
    def section(id,title,body):
        blocks.append((id,title,f'<section id="{id}"><h2>{title}</h2>{body}</section>'))
    section('scores','评分对照',table(['数据与策略','主场景数 × 种子数','v1.1 PDMS','v2.2 单阶段 ePDMS'],rows)+
      '<p>单位为分，满分 100。全量 NAVTEST 有 44 个采集会话和 136 个日志，按每个预定种子的完整场景均值再平均。TUNE 快筛每个日志取一个主场景，首种子固定为 20261121。v2 在原切分的前后相邻样本间计算跨帧舒适度，各版本复核有效掩码。</p>')
    if parent_comparison:
        paired=parent_comparison['metrics']
        units=(('1','v1.1 PDMS'),('2','v2.2 单阶段 ePDMS'))
        metric_rows=[]
        for v,label in units:
            item=paired[v];lo,hi=item['session_ci']
            metric_rows.append([label,f'{item["parent"]:.2f}',f'{item["trial"]:.2f}',f'{item["delta"]:+.2f}',f'[{lo:+.2f}, {hi:+.2f}]'])
        seed_rows=[]
        for seed in ('20261121','20261122','20261123'):
            first,second=[paired[v]['per_seed'][seed] for v,_ in units]
            seed_rows.append([seed,f'{first["trial"]:.2f}',f'{first["delta"]:+.2f}',f'{second["trial"]:.2f}',f'{second["delta"]:+.2f}'])
        pre=root/'v016-visual-axles/fulltest/FREEZE.json'
        text='<p>原轮次选定 v010 后，本次按指定版本追加完整测试。v016 沿用 v010 的前摄、单轨迹解码和网络结构，训练视觉校准头时额外约束前轴、后轴相对人驾轨迹的横向误差。全量计分复用相同的单样本 Edge 输出和冻结图像特征，对 v016 的轨迹重新运行两版官方评分器。'+link(pre,'补测前冻结记录')+'</p>'
        text+=table(['指标','v010','v016','配对差（分）','差值 95% 区间'],metric_rows)
        text+='<p>先在相同场景和种子上求差，再按 44 个采集会话成组重采样 10,000 次。同一会话下的场景及三个种子一起抽取。</p>'
        text+=table(['固定种子','v016 PDMS','较 v010','v016 ePDMS','较 v010'],seed_rows)
        directions=(('0','左向'),('1','直行'),('2','右向'))
        route_rows=[]
        for key,label in directions:
            m1=paired['1']['by_command'][key];m2=paired['2']['by_command'][key]
            route_rows.append([label,f'{m1["tokens"]:,}',f'{m1["delta"]:+.2f}',f'{m2["delta"]:+.2f}'])
        components=paired['2']['components']
        text+='<details><summary>按路线与评分分项复查</summary>'+table(['路线指令','场景数','PDMS 差（分）','ePDMS 差（分）'],route_rows)
        text+=f'<p>v2 可行驶区域合规率变化 {components["drivable_area_compliance"]["delta"]:+.2f} 个百分点；自车进度分项在 100 分制下变化 {components["ego_progress"]["delta"]:+.2f} 分。</p></details>'
        text+=link(supplement,'逐种子配对、路线分组与评分文件指纹')
        section('v016-comparison','v016 与 v010 的全量配对',text)
    if scores and (PUB/'full-scores.svg').exists():
        latestdir=full.parent
        direct_path=latestdir/'direct16.json' if latest!=VERSION else D/'direct/dlc-parity.json'
        note=''
        if direct_path.exists():
            direct=read(direct_path)
            yaw=direct.get('max_yaw_rad',direct.get('max_heading_rad'))
            note=f' 真实 {len(direct["devices"])} 卡对 {direct["cases"]} 个日志的三个同种子样本重新推理，最大位置差 {direct["max_xy_m"]:.3g} m、航向差 {yaw:.3g} rad。'
        text=f'<img src="full-scores.svg" style="width:100%;height:auto" alt="标准 NAVTEST 各冻结策略双版本分数与三个种子的范围"><p>圆点为三个预定种子均值，短横线为三个种子的最低和最高值，虚线为 85 分。{short} 相对第一批原始适配提高 {scores["1"]["overall"]["calibrated"]-scores["1"]["overall"]["original"]:.2f} / {scores["2"]["overall"]["calibrated"]-scores["2"]["overall"]["original"]:.2f} 分。{note}</p>'
        if latest.startswith('v010'):
            text+='<p><b>v010 保留第一批原视野。</b> Edge 以标准历史观测生成一条轨迹；v009 的共享残差头先用本车历史和路线修正八个位姿，v010 再用同一模型冻结的视觉编码器读取当前前摄图，将六个图像区域的特征用于修正这条轨迹。附加编码只输出图像特征。两级校准均使用训练会话的人驾未来作监督，推理只读规划时刻已知的观测。正式计分复用第一批同种子唯一的 Edge 输出，并为完整测试重新提取相机特征及计算两版评分。</p>'
        causal=(root/latest/'causal-input-check.json')
        if causal.exists():
            z=read(causal)
            text+=f'<p>输入隔离实测保留四个真实历史时刻、当时的图像、自车状态及导航指令，含未来、专家轨迹与评分缓存的字段全部剔除。四个真实场景重跑的最大位置变化 {max(i["xy_m"] for i in z["checks"]):.3g} m、最大航向变化 {max(i["yaw_rad"] for i in z["checks"]):.3g} rad。'+link(causal,'精简输入对照')+'</p>'
        if (latestdir/'ACCEPTED.json').exists() and latest!=VERSION:
            audit=read(latestdir/'ACCEPTED.json')
            inc=[audit['metrics'][k] for k in ('1','2')]
            text+=f'<p>相对已全量验收的 v008，{short} 的两项配对提升为 {inc[0]["vs_v008"]:+.2f} / {inc[1]["vs_v008"]:+.2f} 分；会话级 95% 区间分别为 [{inc[0]["ci_vs_v008"][0]:.2f}, {inc[0]["ci_vs_v008"][1]:.2f}] 和 [{inc[1]["ci_vs_v008"][0]:.2f}, {inc[1]["ci_vs_v008"][1]:.2f}]。</p>'
        section('full-figure','全量提升来自哪里',text)
    if scores:
        lines=[]
        for key,label in [('0','左向'),('1','直行'),('2','右向')]:
            c=[scores[v]['by_command'][key] for v in ('1','2')]
            lines.append([label,str(c[0]['tokens']),*[pair(i['wide'],i['calibrated']) for i in c],f'{c[1]["dac_pct"]:.1f}%'])
        ci=[]
        for v in ('1','2'):
            o=scores[v]['overall'];lo,hi=o['ci_vs_wide']
            ci.append(f'v{v} 相对 v000 提升 {o["delta_vs_wide"]:+.2f} 分，会话重采样 95% 区间 [{lo:.2f}, {hi:.2f}]。')
        per_seed=[[str(s),*[f'{scores[v]["by_seed"][s]["calibrated"]:.2f}' for v in ('1','2')]] for s in ('20261121','20261122','20261123')]
        section('groups','路线和种子',f'<p>{" ".join(ci)} 区间按采集会话成簇抽样 10,000 次，同一会话的相邻片段及三个种子共同进入抽样。</p>'+
            table(['官方路线指令','主场景数','PDMS 广角 / 校准','ePDMS 广角 / 校准',short+' v2 可行驶区域合规'],lines)+
            table(['预定种子',short+' PDMS',short+' ePDMS'],per_seed))
    section('cause','哪里存在适配损失',
      '<p>第一批给前广角的物理图像水平视场约 64°，前长焦取自同一张图的中心裁剪。Edge 的前向槽需要约 2 秒历史，而标准四帧只有约 1.5 秒；简单向过去取整还会把最接近 −0.5 秒的图错移一个采样周期。上轮只改前向广角得到全量 +6.89 / +6.34 分，证明相机输入有可恢复的损失。</p>'
      '<p>第一批左右向路线占测试场景 33.6%，贡献与 ReCogDrive RL 的 v2 差距的 89.6%。真实 10 Hz 历史在 1.5 的单独实验有改善，但要读取额外图像；本次 Edge 只使用标准四帧。合成视野、时间失配和训练分布能解释多少损失，需要各自的同总体对照。训练侧轨迹校准的收益同时包含导航、运动和输出分布的修正。</p>'
      +link(NAV,'两模型诊断、实拍对照及第一批来源'))
    optics=root/'dev96-paired.json'
    if optics.exists():
        evals=read(optics); optics_rows=[]
        tags={'v000-wide':'120° 合成前广角','v001-brown-front':'前广角校正源镜头畸变','v002-brown-cross':'再合成左右交叉广角','v003-native-front':'匹配原车前镜头标定','v004-native-cross':'原车标定扩展至交叉相机','v005-action-half':'单次扩散初始噪声减半','v006-action-zero':'单次扩散初始噪声归零'}
        for version,meaning in tags.items():
            q=evals[version]['metrics'];v=q['2'];ci=v['log_ci']
            optics_rows.append([version,meaning,f'{q["1"]["trial"]:.2f}',f'{v["trial"]:.2f}',f'{v["delta"]:+.2f} [{ci[0]:.2f}, {ci[1]:.2f}]'])
        section('optics','单独改变相机或采样能提高多少',
            '<p>同一组 96 个 TUNE 日志、同一种子，每个场景只生成一条轨迹。所有视觉和采样变体都使用冻结的原始 Edge。末列为相对 v000 的 ePDMS 配对差和 95% 日志自助区间。原车镜头标定与交叉相机组合的点估计最高，区间跨零；这组数据支持扩大验证，单凭该组数据还无法推广。</p>'+
            table(['版本','变化','PDMS','ePDMS','ePDMS 差与区间'],optics_rows)+link(optics,'全部分项和逐版本配对'))
    section('method','一条轨迹怎样校准',
      '<p>v008 每种子运行一次冻结的 Edge，输出未来 0.5 至 4 秒的八个位姿。两层残差网络读取这八个位姿、四个已观测时刻的相对自车位姿与速度/加速度、相对时间和标准导航指令，为各航点预测有界的纵向、横向和航向修正。它不生成备选路线。视觉证据通过 Edge 的这条轨迹进入校准器，地图、评分器和未来状态均不进入部署输入。</p>'
      '<p>训练以 112 个 TRAIN 采集会话的 16,384 个不同场景、49,152 条固定种子轨迹为例，用人驾未来作监督。另 8 个 TRAIN 会话用于早停，平均位移误差从 1.486 m 降至 0.650 m。余下 10 个 TRAIN 会话用于独立确认。TUNE 的 32 个会话和 NAVTEST 的 44 个会话与上述集合互斥。v008 沿用拟合时的第一批原视野；v007 使用相同参数和合成前广角，在独立的 32 个 TUNE 日志上测得 86.44 / 87.17，样本量不足以确认相对广角的提升。</p>')
    if (D/'confirm768/figure.json').exists():
        fig=read(D/'confirm768/figure.json')
        gains=fig['Improved']['group_count'];losses=fig['Declined']['group_count']
        section('examples','校准如何改变轨迹',
            f'<img style="width:100%;height:auto" src="confirm-paths.svg" alt="两个确认场景中人驾、原始和校准轨迹的前向与横向位移"><p>确认集首种子的 768 个端点中，{gains} 个 ePDMS 提高，{losses} 个下降，余下 {768-gains-losses} 个在 0.00001 分内相同。左右两例分别取提升组、下降组的中位数。横轴向前、纵轴向左，单位米，航点间隔 0.5 秒；两幅图独立缩放。人驾轨迹仅用于评分结束后的绘图。</p>'+link(D/'confirm768/figure.json','两例 token 与选择规则对应数值'))
    r9=root/'v009-original-large'
    if (r9/'smoke.json').exists():
        lines=[]
        for stage,label in [('dev2048','开发 · 2,048 个端点'),('confirm3072','确认 · 3,072 个端点')]:
            f=r9/stage/'PARENT_COMPARISON.json'
            if f.exists():
                q=read(f)['results']
                lines.append([label,*[pair(q[v]['parent'],q[v]['child']) for v in ('1','2')],link(f,'配对证据')])
        text='<p>v009 仅把训练场景数从 16,384 增加到 65,536，复用同一批 112 个训练会话，与 v008 共用网络、输出约束和早停目标。验证集平均位移误差从 0.650 m 降到 0.609 m。下面两组 TUNE 端点分别位于 16 个互不重叠的会话，整行采用三个固定种子。表中每格依次为 v008 / v009。</p>'
        text+=table(['TUNE 总体','v1.1 PDMS','v2.2 ePDMS','原始记录'],lines) if lines else ''
        if (root/'f003-vision/FIT_SOURCE.json').exists():
            text+='<p>f003 分支另外使用 Edge 自身冻结的视觉编码器读取规划时刻的前视图，给同一条轨迹增加视觉条件校准。DSW 已验证提取与训练入口。'+link(root/'f003-vision/FIT_SOURCE.json','单轨迹视觉分支配置')+'</p>'
        if (root/'v011-original-mirror/smoke.json').exists():
            mirror=root/'v011-original-mirror'
            text+='<p>v011 保持训练场景数和部署输入不变，训练时随机镜像路线、历史运动与监督轨迹。该分支独立存档并通过真实图像冒烟。'+link(mirror/'smoke.json','v011 实跑回执')+' · '+link(root/'f004-mirror/reflection.json','物理坐标镜像校验')+'</p>'
            for stage,count in [('dev2048',2048),('confirm3072',3072)]:
                f=mirror/stage/'PARENT_COMPARISON.json'
                if f.exists():
                    q=read(f)['results']
                    text+=f'<p>v011 在 {count:,} 个 TUNE 主场景上，相对 v009 的两项增益为 {q["1"]["delta"]:+.2f} / {q["2"]["delta"]:+.2f} 分。'+link(f,'镜像配对证据')+'</p>'
        diagnosis=r9/'dev2048/diagnostics/SUMMARY.json'
        if diagnosis.exists():
            study=read(diagnosis);off=study['groups']['offroad'];on=study['groups']['onroad']
            text+=f'<p>训练侧诊断覆盖 2,048 个 TUNE 端点和三个固定种子。{100*off["fraction"]:.1f}% 的轨迹失去可行驶区域分。第 4 秒相对人驾的横向绝对误差中位数，驶出区域组为 {off["lat4_abs_p50_m"]:.2f} m，区域内组为 {on["lat4_abs_p50_m"]:.2f} m。离线分组揭示相关性；为检验横向误差能否通过训练修复，v012 的配方在监督项中加入车辆前轴和后轴的横向偏差。'+link(diagnosis,'开发侧误差与分母')+' · '+link(root/'f005-axle-loss/SOURCE.json','横向损失配方和哈希')+'</p>'
            for stage,count in [('dev2048',2048),('confirm3072',3072)]:
                f=root/'v012-original-axle'/stage/'PARENT_COMPARISON.json'
                if f.exists():
                    q=read(f)['results'];text+=f'<p>v012 在 {count:,} 个 TUNE 端点上较 v009 的两项配对差为 {q["1"]["delta"]:+.2f} / {q["2"]["delta"]:+.2f} 分。'+link(f,'配对统计')+'</p>'
        later=[('v010-original-visual','增加当前前视图像特征'),('v013-original-route','用导航指令调节共享校准头'),('v014-wide-large','扩样校准头配合合成广角'),('v015-three-views','增加当前左右前视图像特征'),('v016-visual-axles','前视视觉头增加前后轴横向监督')]
        trials=[]
        for version,desc in later:
            if not (root/version/'smoke.json').exists():continue
            values=[]
            for stage in ('dev2048','confirm3072'):
                ds=root/version/stage
                if all((ds/f'v{i}.json').exists() for i in (1,2)):
                    values.append(pair(*(read(ds/f'v{i}.json')['score'] for i in (1,2))))
                else:values.append('待验收' if any(ds.glob('edge85*.json')) else '未测')
            trials.append([version,desc,*values,link(checked(version)/'CHECKPOINT.json','版本档案')])
        if trials:
            text+=table(['版本','变更','2,048 端点 PDMS / ePDMS','3,072 端点 PDMS / ePDMS','复查'],trials)
        if parent_comparison:
            text+='<p>v010 在原轮次达到双 85 的停止条件，随后按指定版本对 v016 追加独立记录的全量测试。各版本的开发分数和 NAVTEST 补测分数分别列出。</p>'
        elif (root/'formal-rounds.json').exists() and read(root/'formal-rounds.json')['status']=='verified_target':
            text+='<p>第二轮预先规定达到完整测试双 85 后停止追加 NAVTEST 选型。v016 等后续候选的训练侧分数与档案继续保留，正式对外成绩采用已通过全量与硬件验收的 v010。</p>'
        section('next','后续单轨迹适配',text)
    mdl='https://huggingface.co/nvidia/Alpamayo-1.5-10B'
    repo='https://github.com/NVlabs/alpamayo-recipes/tree/main/recipes/alpamayo2edge_sft'
    section('related','外部工作的参考范围',
      '<p><b>CLAP 在 NAVSIM 上直接适配了 Alpamayo-R1.5。</b> Zhu 等人（arXiv，2026 年 5 月）冻结四摄像头模型，为 42 个困难路段分别训练软提示。优化使用 1,440 个 trainval 帧，测试使用相同路段的另外 3,810 帧。表 1 的 4 秒 ADE 从 1.342 m 降到 1.185 m，困难帧从 2.998 m 降到 2.281 m。论文设想按路段位置检索提示；本实验所有场景使用相同参数和官方可观测输入。论文报告的 ADE 与完整 NAVTEST 的 PDMS/ePDMS 不能直接换算。'+link('https://arxiv.org/html/2605.17284v1#S5','CLAP 实验与表 1')+'</p>'
      '<p>BridgeSim 将官方原始 Alpamayo-R1 权重接入其 NavHard 闭环环境，在 8 秒、重规划间隔 5 个仿真步的条件下报告 ePDMS 64.69。模型代际、闭环时长和数据总体均不同。'+link('https://arxiv.org/html/2604.10856v1','BridgeSim 表 4')+'</p>'+
      '<p>NVIDIA 在 1.5 模型卡列出 NAVSIM-ReCogDrive 和 NAVSIM-Traj 两项训练来源，并提供 Edge 的视觉语言模型与轨迹专家联合微调配方。公开发表的任务、权重和评价口径有别，不能据此推断同款 Edge 在标准 NAVTEST 的两项得分。'+link(mdl,'官方 1.5 模型卡')+' · '+link(repo,'官方 Edge 微调配方')+' · '+link('https://huggingface.co/nvidia/Alpamayo2-Edge','Edge 输入时序和官方已披露的评测')+'</p>'
      '<p>ReactBench-AD 在修改后的危险场景测试反应，另一项交互世界模型工作在挑选的长尾场景使用冻结 1.5。第三方 NavSim Agent 的取图实现与默认传感器申请帧数也有差异。具体输入、样本量和固定源码入口见上一份报告。'+link(os.path.relpath(NAV,PUB)+'#related','同类工作与输入配置')+'</p>')
    links=[(TASK/'PLAN.md','实验协议'),(TASK/'VERSIONS.md','所有版本、配置差异和运行回执'),(TASK/'CHECKPOINTS.md','回退说明'),
           (checked(VERSION)/'CHECKPOINT.json','v008 只读档案'),(checked(VERSION)/'training/recipe.json','训练配方'),(checked(VERSION)/'training/split.json','训练会话与样本清单指纹'),
           (D/'direct/dsw-measured.json','DSW 三种子真实推理逐点核验'),(root/'v007-wide-residual/transfer/ACCEPTED.json','TUNE 结果'),
           (root/'v000-wide/rollback.json','基线回退实测'),(D/'confirm768/inputs/MANIFEST.json','独立确认的 768 场景')]
    for path,label in [(D/'confirm768/v1.json','独立确认 v1'),(D/'confirm768/v2.json','独立确认 v2'),(D/'fulltest/FREEZE.json','测试前冻结选型记录'),(full,'全量配对统计'),(D/'fulltest/v1-paired.csv','全量 v1 逐样本与种子'),(D/'fulltest/v2-paired.csv','全量 v2 逐样本与种子'),(parity,'16 卡实际重放一致性')]:
        if path.exists(): links.append((path,label))
    for f in comparisons:
        version=f.parent.parent.name
        if version==VERSION:continue
        for name,label in [('ACCEPTED.json','完整科学验收与种子/轨迹/硬件核查'),('FREEZE.json','测试前选型'),('comparison.json','全量配对统计'),('direct16.json','32 个测试日志端到端复核'),('v1-paired.csv','PDMS 逐场景'),('v2-paired.csv','ePDMS 逐场景')]:
            data=f.parent/name
            if data.exists():links.append((data,version+' '+label))
    links.extend([(TASK/'ACTIVE.json','当前推荐和历次指针切换'),(root/'archive-audit.json','逐文件及父版本完整性检查')])
    rollback=root/'final-rollback-replay.json'
    if rollback.exists():links.append((rollback,'已退回 v008 再按当前推荐运行的真实图像对账'))
    links.append((TASK/'README.md','运行完整配置和回退到旧版本的命令'))
    section('archive','复现与回退','<p>每次改动生成独立的只读版本，记录父版本、源码、配置、清单、增量参数和 SHA-256。默认策略由 ACTIVE.json 单独指定。任务包内运行下列命令可回退到已全量实测的合成前广角版本；切换记录写入该指针的历史。</p>'
            "<pre>python3 -B code/checkpoint.py activate v000-wide --reason '回退至前广角基线'</pre>"
            '<details open><summary>复核资料</summary><ul>'+''.join('<li>'+link(p,l)+'</li>' for p,l in links)+'</ul></details>')
    css="""*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f4f5ef;color:#19322d;font:16px/1.75 system-ui,sans-serif}aside{position:fixed;left:0;top:0;width:215px;height:100vh;padding:56px 25px;border-right:1px solid #ccd5c9}aside a{display:block;margin:9px 0}main{max-width:1100px;margin:0 auto 0 max(250px,18vw);padding:45px 4vw 85px}header{padding:1em 0;border-bottom:3px solid #216950}h1{font-size:clamp(32px,4.4vw,68px);line-height:1.15;margin:15px 0}h2{font-size:27px;letter-spacing:-.04em}header p{font-size:20px;max-width:75ch}section{padding:1.1em 0;border-bottom:1px solid #c9d1c5}a{color:#186449;text-underline-offset:3px}.table{overflow:auto}table{width:100%;border-collapse:collapse;background:#fff;margin:.8em 0;font-variant-numeric:tabular-nums}th,td{padding:9px;text-align:center;border-bottom:1px solid #d8ded7}th:first-child,td:first-child{text-align:left}th{background:#e3ebe1}pre{padding:15px;background:#e1e9df;overflow:auto}time{color:#526963;font-size:13px}summary{cursor:pointer}li{margin:.25em 0}@media(max-width:800px){aside{position:static;height:auto;width:auto;padding:14px 18px;border:0}aside a{display:inline-block;margin-right:13px}main{margin:0;padding:15px 18px}header p{font-size:17px}}"""
    index=''.join(f'<a href="#{id}">{title}</a>' for id,title,_ in blocks)
    document=f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Alpamayo 2 Edge 单轨迹适配</title><style>{css}</style></head><body><aside>{index}</aside><main><header><time>Alpamayo 2 Edge · NAVSIM · {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}</time><h1>{h}</h1><p>{lead}</p></header>{"".join(s for _,_,s in blocks)}</main></body></html>'
    path=PUB/'report.html'
    tmp=path.with_suffix('.tmp');tmp.write_text(document);tmp.replace(path)
if __name__=='__main__': report()
