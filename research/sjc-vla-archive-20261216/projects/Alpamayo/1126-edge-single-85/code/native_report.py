"""Publish the original-planner results with trained systems retained as historical evidence."""
from pathlib import Path
from html import escape
import os
from statistics import mean
from checkpoint import TASK,checked,read,digest,now,save
PUB=TASK.parent/'doc/work-output'/TASK.name
REC=TASK/'records/native-contract'
from native_cohorts import NAMES
from native_optics_branches import EXTRA
VERSIONS=(*NAMES,*EXTRA)
METHODS=['合成 120° 前广角，历史帧向过去取样','按固定原车标定重投影前方与左右交叉相机','四帧内按时间距离最近的曝光填充历史槽位','相邻自车位姿按恒定车体转动插值','在 v019 上，将前长焦改为按固定光轴及镜头曲线重投影','在 v019 上，增加 v021 的自车历史位姿插值']

def version_index():
    active=read(TASK/'ACTIVE.json')['id']
    lines=['# 原生 2 Edge 适配版本与历史档案','',f'当前默认版本为 **{active}**。每项成绩依次为 v1.1 PDMS / v2.2 单阶段 ePDMS，均为百分制。完整 NAVTEST 的 v018 为主种子，开发胜者 v023 为三种子均值。','',
          '[回退说明](CHECKPOINTS.md) · [历次默认指针](ACTIVE.json) · [选型规则](records/native-contract/SELECTION-2.json)','',
          '| 原生版本 | 父版本 | 输入变更 | DSW | TUNE 96 | 独立 TUNE 384 | 完整 NAVTEST |',
          '| --- | --- | --- | --- | --- | --- | --- |']
    for n,method in zip(VERSIONS,METHODS):
        folder=checked(n);rec=TASK/'records'/n
        cells=[f'[{n}]({(folder/"CHECKPOINT.json").relative_to(TASK)})',read(folder/'CHECKPOINT.json')['parent'],method]
        smoke=rec/'smoke.json'
        cells.append(f'[四场景]({smoke.relative_to(TASK)})' if smoke.exists() else '—')
        for stage in ('dev96','native384','persistent-full'):
            f=rec/stage/'ACCEPTED.json'
            if f.exists():
                receipt=read(f);scores=receipt['scores']
                tag='（有效轨迹）' if receipt.get('native_missing') else ''
                cells.append(f"[{scores['1']:.2f} / {scores['2']:.2f}{tag}]({f.relative_to(TASK)})")
            else:cells.append('—')
        lines.append('| '+' | '.join(cells)+' |')
    lines.extend(['','## 此前版本','','v000–v004 使用旧驱动的文本结束兼容逻辑。v005–v006 还改变了动作初始噪声。v007–v017 采用训练所得的额外规划模块。上述版本和验收记录均可按名称复核。','','[历史复合系统报告](../doc/work-output/1126-edge-single-85/historical-trained-systems.html) · [切换前的原始索引快照](records/native-contract/superseded/VERSIONS.md)','','<details><summary>展开历史配置、哈希和开发成绩</summary>',''])
    prev=(REC/'superseded/VERSIONS.md').read_text().splitlines()
    lines.extend(line.replace('**','') for line in prev if line.startswith('|'))
    lines.extend(['','</details>'])
    dest=TASK/'VERSIONS.md';tmp=dest.with_suffix('.native.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(dest)
def link(p,title):
    return f'<a href="{escape(os.path.relpath(p,PUB),quote=True)}">{escape(title)}</a>'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def loss_section(folder):
    budget=read(folder/'loss-budget.json')['metrics']
    geometry=read(folder/'loss-geometry.json')['observed']
    v1,v2=budget['1'],budget['2']
    terms=[('drivable_area_compliance','驶出可行驶区域'),('ego_progress','路线进度'),
           ('no_at_fault_collisions','有责碰撞'),('two_frame_extended_comfort','相邻两次规划的运动一致性'),
           ('driving_direction_compliance','行驶方向'),('lane_keeping','车道保持'),
           ('time_to_collision_within_bound','预计碰撞时间'),('traffic_light_compliance','信号灯'),
           ('comfort','单条轨迹舒适度（v1）'),('history_comfort','与历史运动的舒适度（v2）')]
    rows=[]
    for key,title in terms:
        vals=[f"{v['points'][key]:.2f}" if key in v['points'] else '—' for v in (v1,v2)]
        rows.append([title,*vals])
    rows.append(['总失分',f"{100-v1['score']:.2f}",f"{100-v2['score']:.2f}"])
    description=(f"<p>以满分 100 为参照，v023 在 v2 共失 {100-v2['score']:.2f} 分。"
        f"其中可行驶区域、有责碰撞、行驶方向及信号灯四个乘数合计占 {v2['gate_points']:.2f} 分。"
        f"{v2['raw_below_one_pct']['drivable_area_compliance']:.2f}% 的有效轨迹触发可行驶区域违规，该项会将整条轨迹的场景分归零。</p>")
    shape=(f"<p>在日志显示四秒移动至少三米的样本中，越界轨迹相对人驾的四秒末端横向偏差中位数为 "
        f"{geometry['moving_dac_fail']['median_absolute_lateral_m']:.2f} 米，区域合规组为 "
        f"{geometry['moving_dac_pass']['median_absolute_lateral_m']:.2f} 米。区域合规但路线进度不足一半的轨迹中，"
        f"末端沿人驾朝向落后的距离中位数为 {-geometry['moving_dac_pass_progress_below_half']['median_signed_longitudinal_m']:.2f} 米。"
        f"以记录航向四秒内改变至少 15° 定义实际转弯，模型转向符号与人驾相同的比例为 "
        f"{geometry['turning']['same_turn_sign_pct']:.1f}%。这些是离线行为对照，人驾轨迹仅用于解释。</p>")
    route=v2['routes']
    distribution=(f"<p>按导航指令，右转平均 {route['右转']['score']:.2f} 分，左转 {route['左转']['score']:.2f} 分，直行 "
        f"{route['直行']['score']:.2f} 分。直行有 {route['直行']['tokens']:,} 个场景，贡献了全体 "
        f"{route['直行']['total']:.2f} 分损失，占 {100*route['直行']['total']/(100-v2['score']):.1f}%。</p>")
    refs=[]
    for name in ('IL','RL'):
        other=budget['ReCogDrive_'+name]
        refs.append([name,f"{other['score']:.2f}",f"{other['score']-v2['score']:.2f}",
            *[f"{v2['points'][k]-other['points'][k]:+.2f}" for k in ('drivable_area_compliance','no_at_fault_collisions','two_frame_extended_comfort')]])
    method=('<p>先计入乘数相对 1 的折损，多项同时失分时对所有施加顺序取平均。剩下的分数按该行实际适用的官方权重拆分；'
        '缺前序的 v2 场景不赋予跨帧项权重。公式逐行还原两版已验收成绩，各种子先对有效轨迹求均值，再等权平均。'
        '所列分数表示已发生的损失，各项单独修复后的涨分需要另行验证。ReCogDrive 使用同一场景总体的本地五次评测，种子协议和训练经历与 v023 有别。</p>')
    return (description+table(['评分项','v1.1 损失（分）','v2.2 损失（分）'],rows)+shape+distribution+
        '<details><summary>与 ReCogDrive 的分差及计算口径</summary>'+
        table(['ReCogDrive','v2 得分','领先 v023','区域违规差额','有责碰撞差额','跨帧一致性差额'],refs)+method+
        link(folder/'loss-budget.json','逐项及导航分组数据')+' · '+link(folder/'loss-geometry.json','四秒运动对照')+' · '+
        link(TASK/'code/native_loss_audit.py','评分拆分源码')+' · '+link(TASK/'code/native_loss_geometry.py','轨迹对照源码')+'</details>')

def main():
    base=TASK.parent/'1126-navsim-adaptation/work/full'
    historical=[read(base/f'v{v}.json') for v in (1,2)]
    active=read(TASK/'ACTIVE.json')['id']
    rows=[];full=[]
    for n,method in zip(VERSIONS,METHODS):
        r=TASK/'records'/n;vals=[]
        for stage in ('dev96','native384','persistent-full'):
            dest=r/stage
            if (dest/'ACCEPTED.json').is_file():
                z=read(dest/'ACCEPTED.json');score=z['scores'];label=' / '.join(f'{score[str(v)]:.2f}' for v in (1,2))
                vals.append(link(dest/'ACCEPTED.json',label+('（有效轨迹）' if z.get('native_missing') else '')))
                if stage=='persistent-full':full.append((n,z))
            else:vals.append('—')
        rows.append([link(checked(n)/'CHECKPOINT.json',n),method,*vals])
    decl='标准四帧直接送入原始 2 Edge，完整 NAVTEST 成绩待验收。'
    finalized=(REC/'RESULT.json').exists()
    if finalized:
        final=read(REC/'RESULT.json');z=read(TASK/'records'/final['reported']/'persistent-full/ACCEPTED.json');sc=z['scores']
        decl=f'开发集选定的 {escape(final["reported"])} 在完整 NAVTEST 三种子上的均分为 <b>{sc["1"]:.2f} PDMS / {sc["2"]:.2f} ePDMS</b>。'
        if final.get('native_missing'):
            decl=f'开发集选定的 {escape(final["reported"])} 在全部 12,146 个场景上运行了三个种子。{final["produced_trajectories"]:,} / 36,438 次成功输出，按种子分别对有效轨迹评分后取均值为 <b>{sc["1"]:.2f} PDMS / {sc["2"]:.2f} ePDMS</b>。'
        if not final['threshold_met']:
            decl+=f'双 85 尚未达到。两项距 85 分别为 {85-sc["1"]:.2f}、{85-sc["2"]:.2f} 分。'
    sections=[]
    def section(key,title,value):sections.append((key,title,f'<section id="{key}"><h2>{title}</h2>{value}</section>'))
    section('results','原生规划成绩',f'<p>每个场景、每个种子只调用一次官方预测。96 日志快筛使用首种子。独立 TUNE 的 384 个端点来自另外 76 个日志，共 30 个采集会话。独立 TUNE 统一使用 20261121、20261122、20261123。完整 NAVTEST 的参照 v018 评主种子 20261121，开发胜者 v023 评三个种子。每格依次为 v1.1 PDMS、v2.2 单阶段 ePDMS，满分 100。横线表示该栏无已验收成绩。</p>'+table(['版本','输入适配','TUNE 96','独立 TUNE 384','NAVTEST 12,146'],rows))
    loss_dir=TASK/'records/v023-stock-rig-motion/persistent-full'
    if all((loss_dir/name).exists() for name in ('loss-budget.json','loss-geometry.json')):
        section('loss','当前主要失分原因',loss_section(loss_dir))
    if (REC/'FREEZE.json').exists():
        decision=read(REC/'FREEZE.json')
        names=[n for n in VERSIONS if n!=decision['reference']]
        def delta(d):
            a,b=d['session_ci']
            return f"{d['delta']:+.2f} [{a:+.2f}, {b:+.2f}]"
        pairs=[[n,*[delta(decision['confirmation'][n][str(v)]) for v in (1,2)]] for n in names]
        description=f'<p>以 v018 的同场景、同种子表现为参照，两项平均提升都为正时，按较小的那项提升排序。开发端胜者为 <b>{escape(decision["winner"])}</b>。括号内是按采集会话成组重采样的 95% 配对区间，单位为分。</p>'
        if finalized:
            paired=final['full_paired_vs_reference']
            description+=f'<p>在完整 NAVTEST 的共同主种子 20261121 上，开发胜者相对参照的配对差为 <b>{delta(paired["1"])} PDMS</b> 和 <b>{delta(paired["2"])} ePDMS</b>。主种子有效配对分别覆盖 {paired["1"]["endpoints"]:,} 和 {paired["2"]["endpoints"]:,} 个端点，数据来自 136 个日志与 44 个采集会话。按预定的同种子双指标条件，当前默认配置为 {escape(final["recommended"])}。</p>'
        section('comparison','输入校准的配对比较',description+table(['独立 TUNE 方案','PDMS 差值 [95% 区间]','ePDMS 差值 [95% 区间]'],pairs))
    if finalized and (REC/'FULL-AUDIT.json').exists():
        audit=read(REC/'FULL-AUDIT.json')['versions'][final['reported']]['statistics']
        rows_by_route=[]
        for route in ('左转','直行','右转','其他指令'):
            if route not in audit['2']['routes']:continue
            v1=audit['1']['routes'][route];v2=audit['2']['routes'][route]
            rows_by_route.append([route,str(v1['scenes']),f"{v1['metrics']['score']:.2f}",f"{v2['metrics']['score']:.2f}",
                                 f"{v2['metrics']['drivable_area_compliance']:.2f}",f"{v2['metrics']['no_at_fault_collisions']:.2f}"])
        breakdown=''
        byroute=final['full_paired_vs_reference']['2'].get('by_route',{})
        if byroute:
            route_rows=[[key,str(row['scenes']),f"{row['first_batch']:.2f}",f"{row['reference']:.2f}",f"{row['final']:.2f}",f"{row['paired_delta']:+.2f}"] for key,row in byroute.items()]
            explanation=''
            if all(c in byroute for c in ('左转','直行','右转')):
                explanation=f'<p>同一主种子下，v023 相对 v018 的 ePDMS 在左转改变 {byroute["左转"]["paired_delta"]:+.2f} 分、右转 {byroute["右转"]["paired_delta"]:+.2f} 分，直行 {byroute["直行"]["paired_delta"]:+.2f} 分。直行覆盖 {byroute["直行"]["scenes"]:,} 个场景，其变化显著影响总体均分。</p>'
            breakdown=explanation+'<details><summary>主种子下，原视野、合成广角与最终适配在转向场景的差距</summary><p>同一场景、同一主种子的 ePDMS。第一批原视野使用旧驱动；v018 与 v023 使用同一官方规划链。</p>'+table(['导航指令','场景数','首批原视野','v018 广角','v023 最终适配','v023 − v018'],route_rows)+'</details>'
        section('routes','不同导航指令下的表现','<p>按当前观测中的导航指令分组，场景数按唯一 token 统计。每个场景等权，对最终汇报版本的三个固定种子求均值。可行驶区域合规和无责任碰撞取 v2 分项。</p>'+table(['导航指令','场景数','PDMS','ePDMS','区域合规','无责任碰撞'],rows_by_route)+breakdown)
    if finalized and final.get('native_missing'):
        missing_rows=[]
        fractions=final['fixed_denominator_bounds']
        for seed,counts in final['coverage']['2'].items():
            missing_rows.append([seed,str(counts['requested']),str(counts['valid']),str(len(counts['no_output'])),str(len(counts['missing_ec_predecessor']))])
        txt=f'<p>官方解码在文本预算耗尽时会返回错误。保留该场景和种子为缺失，原始轨迹与两版评分 CSV 均可追溯。有效均分依各版本的官方评分公式计算，每个种子先取有效场景均分，再等权平均。v2 对缺少前序轨迹的场景按官方规则重新归一其余分项。</p>'
        txt+=table(['种子','应评场景','实际有轨迹','未生成轨迹','缺前序的 v2 舒适度项'],missing_rows)
        txt+=f'<p>若按固定的 36,438 次请求估计，把无轨迹以及受其前序缺失影响的未知场景分分别取 0 或 100，得到 PDMS 的保守范围 [{fractions["1"][0]:.4f}, {fractions["1"][1]:.4f}]，ePDMS 的范围 [{fractions["2"][0]:.4f}, {fractions["2"][1]:.4f}]。范围只度量缺失造成的不确定性。</p>'
        txt+=link(TASK/'work/persistent'/final['reported']/'NATIVE-NO-OUTPUT.json','逐场景、逐种子缺失清单')
        replay=REC/'execution/native-no-output/DSW-official-replay.json'
        if replay.exists():txt+=' · '+link(replay,'原始单进程入口回放')
        section('coverage','解码失败与完整分母',txt)
    if full:
        lines=[]
        for n,z in full:
            for s in z['seeds']:lines.append([n,str(s),f"{z['by_seed']['1'][str(s)]:.2f}",f"{z['by_seed']['2'][str(s)]:.2f}"])
        section('seeds','完整测试的各个种子',table(['版本','种子','PDMS','ePDMS'],lines))
    isolation=''
    if (REC/'COORDINATES.json').exists():
        isolation+='<p>2 Edge 发布动作空间以自车后轴中心为原点。两个 NAVSIM 评分器也以初始后轴位姿解释提交轨迹。四个真实开发场景在两版评分缓存中的当前位置、航向和时间戳与观测逐项一致。模型每 0.1 秒输出的位姿在 0.5、1.0 至 4.0 秒取样，共八点。</p>'+link(REC/'COORDINATES.json','坐标与时钟对账')
    if all((TASK/'records'/n/'causal-input-check.json').exists() for n in VERSIONS):
        checks=[e for n in VERSIONS for e in read(TASK/'records'/n/'causal-input-check.json')['cases']]
        pos=max(e['max_xy_m'] for e in checks);yaw=max(e['max_yaw_rad'] for e in checks)
        isolation+=f'<p>六个版本各在四个真实开发场景重放。另建的输入包只含四帧相机、自车观测、标定和导航指令。与常规入口逐航点比较，最大位置差 {pos:.6g} 米、最大航向差 {yaw:.6g} 弧度。官方模型的两个权重分片均通过 SHA-256 核查。执行环境复用同一个图像处理器实例。</p>'
    section('contract','原生规划与输入校准', '<p>官方权重、文本生成、动作专家和扩散采样均使用发布实现。相机图像只来自规划时刻及之前的四帧，自车历史按模型的时间网格表达。地图评分缓存和人驾未来仅位于离线评测端。</p>'+link(REC/'CONTRACT.json','修正口径')+' · '+link(TASK/'code/native_policy/observed.py','输入适配源码')+' · '+link(TASK/'ACTIVE.json','当前默认与回退历史')+isolation)
    optics=read(TASK.parent/'1126-navsim-adaptation/work/forward_calibration.json')
    measured=f'<p>在已核对的 NAVSIM 实例中，CAM_F0 按畸变标定折算的水平视野约 {optics["brown_full_deg"]:.1f}°，中心长焦裁剪约 {optics["brown_crop_deg"]:.1f}°。物理前摄单独填入 120° 广角槽会遗漏两侧视野。'+link(TASK.parent/'1126-navsim-adaptation/work/forward_calibration.json','该实例的几何测量')+'</p>'
    prefix='../1126-navsim-adaptation/'
    pictures=''.join(f'<figure><img loading="lazy" alt="{title}" src="{prefix}{file}"><figcaption>{title}</figcaption></figure>' for file,title in [('front.jpg','NAVSIM 物理前摄 CAM_F0'),('wide.jpg','同次曝光合成的 120° 前广角'),('tele.jpg','由物理前摄中心裁出的 30° 长焦输入')])
    section('input','原始数据能还原哪些观测','<p>NAVSIM 每 0.5 秒给出一次曝光。原生 Edge 的不同前视与侧视时间槽比这个间隔更密，相同图像会被复用。v020 依实际时间戳在四帧内取最近曝光，所有候选曝光均早于或等于规划时刻。v021/v023 从测得的车体位姿重建模型所需的 0.1 秒网格，用首段运动补足较早的 0.5 秒。</p><div class="pictures">'+pictures+'</div><p>v018 把前摄与同一时刻的左右相机拼出广角。v019、v022 和 v023 使用固定的目标镜头标定重新投影。长焦来源始终是同一张 CAM_F0，裁剪或重投影只能匹配视野，无法恢复专用长焦传感器的光学细节。</p>'+measured)
    engine=REC/'execution'
    if (engine/'PERFORMANCE.json').exists():
        perf=read(engine/'PERFORMANCE.json')
        names={'original':'原串行入口（每卡 1 进程）','overlap1':'预取与复用，每卡 1 进程','overlap2':'预取与复用，每卡 2 进程','overlap4':'预取与复用，每卡 4 进程'}
        measurements=[]
        for key,group in perf['variants'].items():
            measurements.append([names[key],f"{mean(t['post_load_rate'] for t in group):.2f}",
                  f"{mean(t['wall_rate'] for t in group):.2f}",f"{mean(t['utilization'] for t in group):.1f}%",
                  f"{max(t['max_device_memory_mib'] for t in group)/1024:.1f}"])
        body='<p>同一台 16 卡 DLC 上，每种设置分配 4 张物理卡。每张卡独立完成相同的 40 个 TUNE 观测 × 3 个种子。模型加载后的速率和含启动的速率均以单卡每秒轨迹数计。利用率在各组首批轨迹产生后至完成间采样。所有配置的同种子航点与冻结入口逐点一致。</p>'
        body+=table(['推理设置','加载后轨迹/秒/卡','含启动轨迹/秒/卡','平均利用率','峰值显存 GiB/卡'],measurements)
        if (engine/'PIPELINE-VALIDATED.json').exists():
            z=read(engine/'PIPELINE-VALIDATED.json')
            body+=f'<p>在 {z["tune_scenes"]} 个 TUNE 观测、三个种子的流水线验证中，两个评分器各有 16 个实际工作的 CPU 进程。真实同时评分峰值为 {z["measured_peak_active_scoring"]} 个进程。两版逐项结果均与此前评分文件对账。全量对每个模型配置只提交一个包含全部 12,146 场景的计算任务，模型常驻，CPU 分批处理已经落盘的轨迹。</p>'+link(engine/'PIPELINE-VALIDATED.json','CPU 与 GPU 并行复核')
        if full:
            perfrows=[]
            for n,z in full:
                f=TASK/'work/persistent'/n
                if not (f/'COMPUTED.json').exists():continue
                rr=read(f/'COMPUTED.json')
                telemetry=read(f/'TELEMETRY.json')
                reused=rr['already_computed_reference_scenes']
                if n=='v023-stock-rig-motion' and (engine/'native-no-output/interruption.json').exists():
                    reused=read(engine/'native-no-output/interruption.json')['completed_files']
                active_rows=[t['util'] for t in telemetry if t['util'] is not None and t['live_gpu_workers'] and reused<t['complete']<rr['scenes']]
                elapsed=rr['occupied_elapsed_s']
                if (REC/'FULL-AUDIT.json').exists():
                    elapsed=read(REC/'FULL-AUDIT.json')['versions'][n]['computation']['complete_pool_wall_s']
                perfrows.append([n,str(len(z['seeds'])),f"{elapsed/60:.1f}",f"{mean(active_rows):.1f}%" if active_rows else '—',str(reused)])
            if (REC/'execution/native-no-output/interruption.json').exists() and any(n=='v023-stock-rig-motion' for n,_ in full):body+='<p>v023 遇到原生无输出后从已有轨迹接续。用时累计两次计算任务的实际占用时长。v023 的持续出轨迹利用率采自恢复阶段。</p>'
            body+=table(['完整配置','种子数','累计占用计算时长（分钟）','持续出轨迹阶段利用率','接续时已有场景'],perfrows)
        section('execution','并发与完整评测用时',body)
    oldwide=''
    if (REC/'WIDE-REPLAY.json').exists():
        replay=read(REC/'WIDE-REPLAY.json')
        oldwide=f'<p>剔除旧文本结束兼容逻辑后，v018 在主种子 {replay["seed"]} 的全部 {replay["cases"]:,} 个场景中，有 {replay["matched_eight_waypoints"]:,} 个场景的八个航点与历史广角逐点完全相同，两版逐场景分数也完全一致。此复核覆盖一个种子。</p>'+link(REC/'WIDE-REPLAY.json','同种子全量轨迹与分数复核')
    section('history','此前成绩的归属',table(['历史配置','PDMS','ePDMS','实际规划路径'],[
      ['第一批原视野',f"{historical[0]['old']:.2f}",f"{historical[1]['old']:.2f}",'原模型输出，旧驱动含超长文本的动作标记兼容逻辑'],
      ['旧合成前广角 v000',f"{historical[0]['new']:.2f}",f"{historical[1]['new']:.2f}",'仅改前广角，沿用上述旧驱动'],
      ['v010','85.58','85.84','原模型轨迹经额外训练的状态及视觉残差头修正'],
      ['v016','86.43','86.64','额外训练的视觉残差头；训练目标包含前后轴横向误差']])+
      '<p>旧报告把 v010 和 v016 列为 2 Edge 适配成果，判定有误。它们的分数只属于相应的复合规划系统。v005 / v006 改了动作采样分布，也单列为历史消融。</p>'+link(PUB/'historical-trained-systems.html','历史复合系统实验与逐场景证据')+' · '+link(TASK.parent/'doc/work-output/1126-navsim-adaptation/report.html','前一轮相机与帧率诊断')+oldwide)
    extras=[(TASK/'README.md','运行与回退'),(TASK/'VERSIONS.md','逐版档案'),(TASK/'PLAN.md','实验设计')]
    for filename,title in [('SELECTION.json','开发选型规则'),('SELECTION-2.json','长焦和组合方案冻结'),('SDK.json','官方源码及规划链审计'),('FREEZE.json','最终方案冻结'),('RESULT.json','验收结论'),('FULL-AUDIT.json','全量覆盖、路线与配对分项'),('ROLLBACK.json','默认版本与回退版本的逐航点重放')]:
        f=REC/filename
        if f.exists():extras.append((f,title))
    for n,z in full:extras += [(TASK/'records'/n/'persistent-full'/f'v{v}-paired.csv',n+f' v{v} 逐场景成绩') for v in (1,2)]
    extras += [(TASK/'records'/n/'causal-input-check.json',n+' 四帧隔离重放') for n in VERSIONS if (TASK/'records'/n/'causal-input-check.json').exists()]
    extras.append((REC/'EXECUTION-CHANGE.json','全量执行与种子口径'))
    if (REC/'execution/PERFORMANCE.json').exists():extras.append((REC/'execution/PERFORMANCE.json','16 卡并发与逐点复现测量'))
    section('archive','代码与证据','<p>'+' · '.join(link(p,t) for p,t in extras)+'</p>')
    css='*{box-sizing:border-box}body{margin:0;background:#f6f7f2;color:#19372d;font:16px/1.7 system-ui,sans-serif}main{max-width:1160px;margin-left:max(225px,16vw);padding:3vw 4vw 5vw}aside{position:fixed;inset:0 auto 0 0;width:210px;border-right:1px solid #cddace;padding:55px 20px}aside a{display:block;margin:12px 0}a{color:#19654d;text-underline-offset:3px}header,section{padding:16px 0 24px;border-bottom:1px solid #c7d3c9}h1{font-size:clamp(30px,4vw,58px);line-height:1.15}header p{font-size:21px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}th,td{text-align:center;padding:10px;border-bottom:1px solid #d6e0d8}th{background:#e0eae1}th:first-child,td:first-child,th:nth-child(2):last-child,td:nth-child(2):last-child{text-align:left}#results td:nth-child(2),#results th:nth-child(2),#history td:last-child,#history th:last-child{text-align:left}@media(max-width:800px){aside{position:static;width:auto;border:0;padding:10px 16px}aside a{display:inline-block;margin-right:12px}main{margin:0;padding:16px}}'
    css+='.pictures{display:flex;gap:12px}.pictures figure{flex:1;min-width:0;margin:0}.pictures img{width:100%;height:auto}.pictures figcaption{font-size:.86rem}@media(max-width:650px){.pictures{display:block}.pictures figure{margin-bottom:12px}}'
    doc='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原生 2 Edge 的 NAVSIM 输入校准</title><style>'+css+'</style></head><body><aside>'+''.join(f'<a href="#{k}">{t}</a>' for k,t,_ in sections)+'</aside><main><header><h1>原生 2 Edge 的 NAVSIM 输入校准</h1><p>'+decl+'</p></header>'+''.join(s for _,_,s in sections)+'</main></body></html>'
    dest=PUB/'report.html';temp=dest.with_suffix('.tmp');temp.write_text(doc);temp.replace(dest)
    version_index()
if __name__=='__main__':main()
