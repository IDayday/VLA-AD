"""Render the research report from accepted scores. Do not promote incomplete runs."""
import html
import json
from pathlib import Path
from cohorts import TASK,BASE

WORK=TASK/'work'
OUTPUT=TASK.parent/'doc/work-output'/TASK.name
REF='../../../'+TASK.name+'/'
read=lambda p:json.loads(p.read_text())
def table(head,rows):
    h=''.join(f'<th>{v}</th>' for v in head)
    body=''.join('<tr>'+''.join(f'<td>{c}</td>' for c in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'
def link(url,label):
    return f'<a href="{html.escape(url)}">{html.escape(label)}</a>'
def local(p,label):
    return link(REF+str(p),label)
def source(name):
    return '1.5-10B' if name=='1.5' else '2 Edge'
def measures(model,stage):
    out=[]
    for phase,folder in [('standard',WORK),('interpolation',WORK/'interpolation'),('navigation',WORK/'navigation'),('frequency',WORK/'frequency'),('route',WORK/'route')]:
        root=folder/stage/model
        if not (root/'ACCEPTED.json').is_file():continue
        for p in root.glob('*-v1.json'):
            v=p.name[:-8]
            q=root/(v+'-v2.json')
            a,b=read(p),read(q)
            assert a['endpoints']==b['endpoints'] and a['seeds']==b['seeds']
            out.append((v,phase,p,a,b))
    return out
NAMES={'history':'保留四张 2 Hz 图','three':'移除裁剪长焦','history-three':'四张 2 Hz 图＋三前视角','wide':'三相机合成前广角','jitter':'修正时钟抖动','cfg':'官方导航引导 1.5','flow':'光流重建中间帧','dense':'原始 nuPlan 10 Hz','route':'把转向指令译为路线方向'}
def compare(stage):
    rows=[]
    for model in ('1.5','edge-single'):
        for variant,phase,p,a,b in sorted(measures(model,stage)):
            if stage=='holdout' and phase=='frequency':continue
            def score(d):
                lo,hi=d['ci']
                return f"{d['old']:.2f} → {d['new']:.2f}<br><small>{d['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}]</small>"
            rows.append([source(model),NAMES[variant]+'<br><small>'+local(p.with_suffix('.csv').relative_to(TASK),'v1 明细')+' · '+local(p.with_name(variant+'-v2.csv').relative_to(TASK),'v2 明细')+'</small>',
                         f"{a['endpoints']} × {len(a['seeds'])}",score(a),score(b)])
    return table(['模型','适配方案','日志 × 种子','v1.1 PDMS','v2.2 ePDMS'],rows) if rows else '<p>留出结果等待评分验收。</p>'
def report():
    audit=read(WORK/'audit.json')
    traj=read(WORK/'trajectory_audit.json')
    baselines=read(BASE/'summary/summary.json')
    reference=read(TASK.parents[1]/'ReCogDrive/1102-navsim_v2_epdms_evaluation/il_baseline/ACCEPTANCE.json')['populations'][0]
    values={r['model']:{x['version']:x['populations']['TEST']['mean'] for x in baselines['models'] if x['model']==r['model']} for r in baselines['models']}
    baseline=table(['单候选策略','种子数','v1.1 PDMS','v2.2 单阶段 ePDMS'],[[source(m),3,f"{values[m][1]:.2f}",f"{values[m][2]:.2f}"] for m in values]+[['ReCogDrive IL',5,'86.06',f"{reference['IL']:.2f}"],['ReCogDrive RL',5,'90.48',f"{reference['RL']:.2f}"]])
    diagnostics=table(['版本与模型','低于 70','其中 DAC 为零','其中碰撞分项低于 1','左 / 直 / 右指令均分'],
        [[k,v['under70'],v['dac0'],v['nc_lt1'],' / '.join(f"{v['by_command'][str(i)]:.1f}" for i in range(3))] for k,v in audit['metrics'].items()])
    choices=[]
    for name in ('1.5','edge-single'):
        for v,phase,p,a,b in measures(name,'holdout'):
            ok=min(a['ci'][0],b['ci'][0])>0
            choices.append(f"<li><b>{source(name)} · {NAMES[v]}</b>　留出 v1 {a['delta']:+.2f} 分，v2 {b['delta']:+.2f} 分。"+('两版配对区间下界均为正。' if ok else '未达到两版均有可靠收益的推广条件，保留原默认适配。')+'</li>')
    if (WORK/'final.json').is_file():
        final=read(WORK/'final.json')
        choices=[]
        for m,policy in final['policy'].items():
            card='沿用第一批输入' if policy=='baseline' else '采用'+NAMES[policy]
            choices.append(f'<li><b>{source(m)}</b>　{card}。推广要求两版配对差的同时区间下界都高于零。</li>')
    extended=[]
    for stage,title in [('dev','第一组 TUNE'),('confirm','独立 TUNE，同一当前帧'),('holdout','NAVTEST，同一当前帧')]:
        folder=WORK/'frequency'/stage/'1.5'
        if not (folder/'ACCEPTED.json').is_file():continue
        scores=[read(folder/f'dense-v{i}.json') for i in (1,2)]
        def extended_value(d):
            lo,hi=d['ci']
            return f"{d['old']:.2f} → {d['new']:.2f}<br><small>差 {d['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}]</small>"
        extended.append([title,scores[0]['endpoints'],extended_value(scores[0]),extended_value(scores[1])])
    if (WORK/'frequency/holdout/1.5/ACCEPTED.json').is_file():
        g=[read(WORK/f'frequency/holdout/1.5/dense-v{i}.json') for i in (1,2)]
        choices.insert(0,f"<li><b>1.5 的真实历史帧</b>　同一批 {g[0]['endpoints']} 个 NAVTEST 日志，补回实拍 10 Hz 后，v1 增加 {g[0]['delta']:.2f} 分、v2 增加 {g[1]['delta']:.2f} 分。该验证使用额外原始图像。</li>")
    extended_table=table(['1.5 实拍历史帧比较','独立日志数','v1.1 PDMS','v2.2 ePDMS'],extended)
    extra_note=''
    coverage_path=WORK/'frequency/raw-test/coverage.json'
    if coverage_path.exists():
        cov=read(coverage_path)
        extra_note=f"预选的 {cov['quota']} 个 NAVTEST 日志中，{cov['eligible']} 个日志通过同当前帧与时钟检查，{cov['used']} 个取得了完整的实拍历史。"+local('work/frequency/raw-test/coverage.json','覆盖与排除清单')
    whole=''
    stats_path=WORK/'full/statistics.json'
    if stats_path.is_file():
        full=read(stats_path)
        full_rows=[]
        for v,d in full.items():
            main=d['full']
            choices.insert(0,f"<li><b>Edge 全量 v{v}</b>　标准 NAVTEST {main['old']:.2f} → {main['new']:.2f}，差 {main['delta']:+.2f} 分。</li>")
            for cohort in ['full','other_logs']:
                item=d[cohort]
                lo,hi=item['ci']
                full_rows.append([v,'全部场景' if cohort=='full' else '留出抽样之外的日志',item['scenes'],item['logs'],f"{item['old']:.2f}",f"{item['new']:.2f}",f"{item['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}]"])
        whole='<h3>Edge 最终方案的全量复跑</h3>'+table(['版本','总体','场景','日志','原方案','合成广角','配对差及 95% 区间'],full_rows)
        whole+='<p><b>广角收益主要来自转向。</b> v2 左向从 43.70 升至 66.68，右向从 47.13 升至 64.80，直行从 81.66 降至 80.63。全量 DAC 从 80.89 升到 88.22，无责任碰撞分项从 94.01 升到 96.31，v2 路线进度均值接近原版。与 ReCogDrive RL 的基线相比，标准输入下 Edge 缩小了 v1 差距的 34.4%、v2 差距的 47.9%。拼接同时改变了可见区域、目标成像尺度与接缝，实验识别的是这一整体改动的效果。</p>'
        components=[]
        for v,d in full.items():
            for label,k in [('无责任碰撞','no_at_fault_collisions'),('可行驶区域合规','drivable_area_compliance'),('路线进度','ego_progress'),('碰撞时间裕量','time_to_collision_within_bound')]:
                before,after=d['components'][k]
                components.append([v,label,f'{before:.2f}',f'{after:.2f}',f'{after-before:+.2f}'])
        whole+='<details><summary>全量分项与逐场景依据</summary>'+table(['版本','分项','原版','拼接','差'],components)+'<p>'+local('work/full/statistics.json','全量、各指令、各种子与独立日志统计')+' · '+local('work/full/v1-paired.csv','v1 全量配对')+' · '+local('work/full/v2-paired.csv','v2 全量配对')+'</p></details>'
    conclusion=''.join(choices) or '<li>独立留出尚待验收。当前可复核的是输入缺陷和开发对照。</li>'
    refgroups=read(WORK/'reference_by_command.json')
    group_table=table(['单候选策略','左向 ePDMS / DAC','直行 ePDMS / DAC','右向 ePDMS / DAC'],
        [[m]+[f"{r['score']:.1f} / {r['drivable_area_compliance']:.1f}" for r in sorted((q for q in refgroups if q['model']==m),key=lambda r:r['cmd'])] for m in ['1.5','edge-single','ReCogDrive IL','ReCogDrive RL']])
    fig=''.join(f'<figure><img src="{n}.jpg" alt="{s}"><figcaption>{s}</figcaption></figure>' for n,s in [('front','NAVSIM 原始 CAM_F0'),('tele','第一批 30° 长焦裁剪'),('wide','实验性 120° 水平拼接')])
    nav=''.join(f'<a href="#{k}">{t}</a>' for k,t in [('baseline','同场景基线'),('inputs','输入适配'),('score','低分原因'),('dev','配对开发实验'),('hold','独立留出'),('related','公开工作'),('audit','复核与边界')])
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Alpamayo 在 NAVSIM 上的跨传感器适配</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f6f7f4;color:#182822;font:16px/1.7 system-ui,sans-serif}}nav{{position:fixed;left:0;top:0;bottom:0;width:200px;background:#173d36;color:#eef8ef;padding:42px 20px}}nav a{{color:inherit;display:block;padding:5px 0;text-decoration:none}}main{{max-width:1220px;margin-left:200px;padding:30px clamp(20px,4vw,65px) 100px}}h1{{font-size:clamp(28px,3.5vw,48px);line-height:1.18}}h2{{margin:44px 0 10px;color:#194d41;line-height:1.3}}a{{color:#196351}}th,td{{padding:9px 12px;text-align:center;border-bottom:1px solid #d6e0da}}th{{background:#e6eee8}}table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}.scroll{{overflow:auto}}small{{white-space:nowrap;color:#3b5a4e}}.photos{{display:flex;gap:8px}}figure{{margin:0;flex:1;min-width:0}}figure img{{width:100%}}figcaption{{font-size:.83rem}}.lead{{border-left:4px solid #25816c;padding:8px 18px;background:#e6f0e9}}details{{background:#fff;padding:12px 18px;margin:10px 0}}summary{{cursor:pointer;font-weight:600}}@media(max-width:780px){{nav{{position:static;width:auto;padding:12px 18px;display:flex;flex-wrap:wrap;gap:10px}}main{{margin:0;padding:18px 14px}}.photos{{display:block}}}}</style><nav>{nav}</nav><main>
<h1>Alpamayo 在 NAVSIM 上的跨传感器适配</h1><div class="lead"><b>两种模型都存在可测量的输入失配。</b> 1.5 的四个视觉槽只有两个真实时刻，Edge 会因毫秒级采样偏差少看一张关键历史图。两者均缺独立前置长焦，前广角也明显偏窄。修复输入后分数的变化取决于模型和方案。<ul>{conclusion}</ul></div>
<h2 id="baseline">同一组 12,146 个测试场景上的基线</h2>{baseline}
<p>分数为 0–100，各种子先完整计分再取均值。两种 Alpamayo 产生同一条轨迹交两版评分器。ReCogDrive 的数字取本地原始 IL、RL 模型验收；RL 的训练直接使用 NAVSIM PDMS 奖励。三个 Alpamayo 种子在每个场景分别复用相同的随机初态，1.5 的 v1 均分从 54.38 到 62.47，Edge 从 69.92 到 70.99。训练目标和抽样波动均影响横向差距。{link('../../../../ReCogDrive/1109-final_results_source_audit/local_results.csv','本地 RL v1 基线')} · {link('../../../../ReCogDrive/1010-il_baseline/README.md','本地 IL v1 基线')} · {link('../../../../ReCogDrive/1102-navsim_v2_epdms_evaluation/il_baseline/ACCEPTANCE.json','本地两模型 v2 验收')} · {link("https://xiaomi-research.github.io/recogdrive/","ReCogDrive 官方方法")}</p>
<p>NAVHARD 的 225 组两阶段、反应式评测中，第一批 1.5 / Edge 得 13.60 / 21.50。本文的改动用单阶段同场景的双版本分数验证。HUGSIM 与 AlpaSim 会反复规划、接受新图像，场景分布和评分函数也不同，其相对名次无法决定这里应得多少分。</p>
<h2 id="inputs">模型实际看到了什么</h2><div class="photos">{fig}</div>
<p>同一开发场景的三种前向输入。12,107 / 12,146 个 NAVTEST 场景的前摄焦距为 1,545 像素，按宽 1,920 像素的针孔近似算得水平视场约 63.7°。同一套标定若对原始像素应用所附 Brown 畸变模型，主点所在行的两端张角约 72.2°，裁剪区域约 30.7°，两种估法均低于前广角目标。第一批将它放入标称 120° 的输入槽，又从同一张图裁出约 828 × 466 像素，放大送给 30° 长焦槽。裁剪保留了中心区域的尺度，但不能恢复原本未拍到的侧方或远处细节。拼接利用 L0/F0/R0 标定转动视线，忽略基线平移、畸变残差和近物深度，接缝可能改变车辆外形。</p>
<p><b>1.5。</b> 期望四张相隔 0.1 秒的图。在四张 NAVSIM 历史中按目标槽向过去取图，实际通常为约 −0.5、−0.5、−0.5、0 秒，全部 12,146 个场景都只有两个时刻。四张真实 NAVSIM 图跨约 1.5 秒，能提供更多运动信息，也会把画面运动的时间跨度扩大约五倍。</p>
<p><b>2 Edge。</b> 两路前向相机需要 −2、−1、−0.5、−0.1、0 秒，其他四路需要 −1、−0.1、0 秒。四张标准输入实际只覆盖约 1.5 秒。以 −0.5 秒槽为例，向前取整使 6,203 个场景误差至少 250 毫秒。允许在已观测历史内选相差 50 毫秒以内的最近帧后，此类场景只剩 6 个，绝对误差的第 95 百分位为 0.379 毫秒。这里核算的是 NAVSIM 日志时间，原始相机曝光与日志时钟另有偏移。</p>
<h2 id="score">低分集中在哪些场景</h2>{diagnostics}
<p>每行分母为 12,146 个场景 × 3 个种子，低分定义为单条得分严格小于 70。DAC 表示可行驶区域合规，一次越界足以令全轨迹得零分。DAC 和碰撞可以同时失败，因此表中两列可以重叠。直行 8,070 场，左向 2,501 场，右向 1,575 场。NAVSIM 指令描述前方约 20 米的路线方向，还覆盖换道和急弯；第一批将它统一翻成左转、直行、右转。测试中没有 unknown。{link("https://github.com/autonomousvision/navsim/blob/main/docs/agents.md","NAVSIM 输入契约")}</p>
{group_table}<p><b>Edge 距 ReCogDrive RL 的 13.24 分 ePDMS 差距，其中 11.85 分来自左右路线。</b> 两类共占 33.6% 的场景，贡献 89.6% 的总差。1.5 相应的占比为 48.5%，它的直行差距也大。这里是按场景占比进行的分数分解，无法把转向指令、路况难度、训练域和相机缺失分别归因。{local('work/reference_by_command.json','相同场景逐组对账')}</p>
<p>用记录中约 4 秒后的位姿单独诊断，过滤实际前移不足 3 米或航向变化不足 15° 的轨迹，剩下每模型 {traj['1.5']['turn_n']:,} 条场景×种子。1.5 和 Edge 与人驾转向同号的比例分别为 {traj['1.5']['same_sign']:.1%}、{traj['edge-single']['same_sign']:.1%}。这些场景的人驾绝对转角中位数为 39.8°，模型分别为 50.5°、51.4°。起步半秒平均前向速度与当前记录速度的绝对差中位数为 0.16、0.20 m/s。结果不支持大范围左右翻转、时间单位或全局速度尺度错误；转弯幅度、时机会继续影响越界和碰撞。人驾轨迹是一个可行参考，不能据此判定每条不同的模型轨迹都失败。</p>
<h2 id="dev">在开发日志上逐项改变输入</h2>{compare('dev')}
<p>每格第一行是同一批日志的原版和新版均分，第二行是配对差及 95% 日志自助区间。每日志固定一个主场景，取其官方切分中的上一场景补齐跨帧舒适度。普通输入用 32 个 TUNE 日志、一个种子。真实 nuPlan 10 Hz 用 32 个拥有可核对原图的 TUNE 日志、三个种子；原版只读取 NAVSIM 图像，后视相机为避免越过规划时刻可能向前移一个原始相机周期。Edge 在这里也获得了标准四帧之外的 −2 秒实拍，所以 Edge 的差值同时包含频率、时窗和曝光对齐的影响。两组日志和基线均值可能不同。每一行只与本行旧值相比。</p>
<h3>1.5 的真实 10 Hz 复核</h3>{extended_table}<p>扩展输入仅用于诊断和原始数据可用的应用。独立 TUNE 和 NAVTEST 两组均要求当前三路前摄与归档原图逐字节一致，复用同一物理前摄生成的长焦裁剪、原自车姿态、导航、输出采样与评分器。只替换规划时刻之前的历史图像。{extra_note} {local('run_high_rate.py','扩展输入推理入口')}</p><p>在同样 96 个主 token 上，ReCogDrive RL 五种子为 89.12 / 81.33。1.5 补回历史帧后分别缩小了与它差距的 49.5% 和 67.0%。1.5 的 ePDMS 增益随速度分组呈现差异。纵向速度绝对值低于 1 m/s 的 17 场平均 +3.07，1 至不足 8 m/s 的 58 场 +12.25，至少 8 m/s 的 21 场 +17.50。较快场景的结果符合真实帧提供运动线索的解释。速度与路况也有关，当前实验能分离历史图像的总效果。真实 10 Hz 提供的是标准输入之外的观测。{local('work/matched-reference.json','同 token 参照')} · {local('work/pilot-sensitivity.json','分指令、分种子和采集会话区间')}</p>
<h2 id="hold">标准输入验证</h2>{whole}{compare('holdout')}
<p>普通输入候选在 TUNE 按两版配对均值预选，再在 NAVTEST 96 个不同日志、三个固定种子上复验。每个日志抽一个主 token，日志等权，与第一批按 12,146 个场景等权的全量成绩分开解读。自助法先合并同场景三个种子，再按日志重采样 10,000 次。96 个日志来自 36 个采集会话。留出单项差用日志级 95% 区间，推广时使用 97.5% 双侧区间。Edge 全量复跑按 44 个采集会话整组重采样，报告场景等权的配对均值差。分项差和逐条输赢见 CSV。</p>
<details><summary>同一输入改动怎样让一个场景获救、另一个场景退化</summary><img src="paths.png" width="920" style="max-width:100%;height:auto" alt="两个 NAVTEST 场景的原始、拼接广角与人驾轨迹"><p>三条曲线均落在规划时刻的自车坐标系中，横轴向右、纵轴向前，单位为米，点距 0.5 秒。左例中三个种子都由 0 升到 100，图示种子的 DAC 从 0 变为 1。右例图示种子的 DAC 从 1 变为 0，得分由 93.5 降为 0。两例取自受控对照，不代表总体出现频率。它们说明有限的横向或纵向偏差也可能跨过乘法评分门槛。{local('work/case_examples.json','原始记录与种子')}</p></details>
<h2 id="related">公开工作实际怎样使用 NAVSIM</h2>
<p><b>NVIDIA 模型卡。</b> 1.5 明确列出 NAVSIM-ReCogDrive、NAVSIM-Traj 两种训练来源。未披露这两项占比、场景清单或两版 PDMS 专项收益。官方亦发布 1.5 和 Edge 的后训练配方。可核验资料尚未提供与本实验同权重、完整 NAVTEST、单候选同时比较 v1/v2 的外部成绩和专项后训练权重。{link('https://huggingface.co/nvidia/Alpamayo-1.5-10B','1.5 模型卡')} · {link('https://github.com/NVlabs/alpamayo-recipes','官方配方')}</p>
<p><b>ReactBench-AD。</b> 在 ReactNAV 的 3,228 个样本上保留三个前视角、四张 2 Hz 图像，插值自车位姿并传入导航文本。报告的是插入行人或车辆后的危险反应，Alpamayo 2 对照用 Super。三前视角＋四帧构成了本文 1.5 的一个受控对照。{link('https://arxiv.org/html/2611.20011v1','论文附录 B.1')}</p>
<p><b>公开 NavSim Agent。</b> ikutasama 的 1.5 仓库使用 F0、L0、R0，构造四槽输入、插值自车姿态并解码八个航点。其 Agent 的取图函数能处理历史，但 get_sensor_config 只请求第 3 帧，默认生成入口也没有传入导航文本；不同调用路径可得到不同的有效历史。单凭 README 无法确认实际四帧覆盖或正式分数。{link('https://github.com/ikutasama/navsim_0616/blob/8b641fa9b8a05e1e1dd904229fd6100fe98ea2a6/navsim/navsim/agents/alpamayo_agent/alpamayo_agent.py','固定版本源码')}</p>
<p><b>Making the World React Realistically。</b> 作者在 288 个 NAVTEST 长尾失败场景中，用单前摄、2 Hz、冻结的 Alpamayo 1.5 驱动自车。研究训练的是周围车辆策略，以交互真实性为主要评价。{link('https://arxiv.org/html/2611.22691v1','论文实验设置')}</p>
<h2 id="audit">复核入口与适用范围</h2>
<details open><summary>数据、抽样和评分</summary><p>{local('PLAN.md','实验计划')} · {local('work/observations.csv','12,146 行输入审计')} · {local('work/audit.json','低分与时钟统计')} · {local('work/trajectory_audit.json','转向与速度复核')} · {local('work/archive-parity.json','归档轨迹重放')} · {local('work/provenance.json','源码与输入指纹')} · {local('README.md','运行说明')} · {local('work/camera_example.json','图片来源')} · {local('work/forward_calibration.json','含畸变视场复算')} · {local('work/dev.json','开发清单')} · {local('work/holdout.json','留出清单')} · {local('work/frequency/dev.json','原始相机逐帧路径与曝光时间')} · {local('work/frequency/capture_audit.json','因果性与时间误差')} · {link('../../../1121-first-baselines/work/navsim/summary/summary.json','第一批正式验收')}</p><p>输出取同一单候选，按相对规划起点的 0.5、1.0 至 4.0 秒取八个自车坐标位姿，航向取旋转矩阵 atan2(R10,R00)。Edge 原生动作空间将 rig 原点定义为后轴中心，v2 评分器同样以当前后轴位姿将相对预测变到世界坐标。v1.1 与 v2.2 使用第一批固定官方评分代码、缓存和跨帧 EC 聚合，并对每个主 token 核对 EC 可用性。无后续观测、专家未来、地图或评分器进入模型。离线转向诊断单独读取后续人驾位姿。</p></details>
<details><summary>实现与环境</summary><p>{local('code/adapter.py','标准相机与时间匹配')} · {local('code/vision.py','前广角重投影')} · {local('code/resample.py','光流与真实帧取样')} · {local('code/frequency_data.py','nuPlan 只读匹配')} · {local('code/evaluate.py','双版本配对评价')} · {local('code/choose_policy.py','开发选型')} · {local('code/cfg_model.patch','导航引导的 SDK 兼容补丁')}。可执行入口为 {local('run_policy.sh','run_policy.sh')}。所有权重冻结。1.5 的 CFG 单候选兼容补丁为去导航前缀补齐多模态类型，并一次性计算前缀与已生成文本的缓存；在进程私有挂载内加载。</p></details>
</main></html>'''
    (OUTPUT/'report.html').write_text(page)
if __name__=='__main__':
    report()
