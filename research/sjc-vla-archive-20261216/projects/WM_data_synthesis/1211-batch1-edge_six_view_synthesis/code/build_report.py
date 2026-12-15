"""Publish the batch report with the complete selected video comparisons embedded."""

from base64 import b64encode
from html import escape as e
import json
import os
from pathlib import Path

from report_media import CAMERAS, GA2_SIDE, MODES, closed_loop_pairs, embedded_path, ga2_pair, offline_pairs


TASK=Path(__file__).resolve().parents[1]
REPORT=TASK.parent/'doc/work-output'/TASK.name
NAMES={'R-3':'配送机器人','R-4':'狗横穿','I-3':'两车斜停占道'}
ACTIONS={'R-3':'减速低速让行，恢复通行','R-4':'减速停车，狗通过后起步','I-3':'先减速，向同向相邻车道借道绕过'}


def read(path):
    return json.loads((TASK/path).read_text())


def link(path, title):
    target=Path(path)
    if not target.is_absolute():
        target=TASK/target
    return f'<a href="{e(os.path.relpath(target,REPORT),quote=True)}">{e(title)}</a>'


def table(headers, rows, long_columns=()):
    head=''.join(f'<th class="{"long" if i in long_columns else ""}">{e(h)}</th>' for i,h in enumerate(headers))
    body=''.join('<tr>'+''.join(f'<td class="{"long" if i in long_columns else ""}">{v}</td>'
                                for i,v in enumerate(row))+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def cell_score(value):
    return f'{value:.3f}'


def data_url(path, mime):
    return f'data:{mime};base64,{b64encode(path.read_bytes()).decode("ascii")}'


def video_pair(identifier, heading, labels, paths):
    players = []
    for label, path in zip(labels, paths, strict=True):
        source = data_url(embedded_path(path), 'video/mp4')
        players.append(f'''<figure><figcaption>{e(label)}</figcaption>
<video controls preload="none" playsinline aria-label="{e(f'{heading} {label}', quote=True)}" src="{source}"></video></figure>''')
    return f'''<div class="video-pair" id="{e(identifier, quote=True)}">
<div class="pair-heading"><strong>{e(heading)}</strong><button class="pair-play" type="button">一起播放</button></div>
<div class="pair-players">{''.join(players)}</div></div>'''


def closed_loop_section():
    path=TASK/'records/phase2-acceptance.json'
    if not path.exists():
        return ''
    acceptance=read('records/phase2-acceptance.json')
    visual=read('records/phase2-visual-review.json')
    if acceptance['status']!='PASS' or acceptance['n_rollouts']!=9:
        raise ValueError('Expected nine accepted closed-loop rollouts')
    rows=[]; scenes=[]
    pairs={(kind,mode):(other,paths) for kind,mode,other,paths in closed_loop_pairs()}
    for record in acceptance['cases']:
        kind=record['category']; modes=record['modes']
        replays=[]
        for mode, mode_title in MODES.items():
            v=modes[mode]
            rows.append((kind,mode_title,str(v['driver_plans']),f"{v['target_gap_m']:.2f}",
                         str(v['target_collision_steps']),'有' if v['native_collision_any'] else '无',
                         ' / '.join(str(k) for k in sorted(set(v['frames'].values()))),
                         link(Path(v['run'])/'metrics.parquet','原生评分')))
            other, paths = pairs[(kind,mode)]
            replays.append(video_pair(f'closed-{kind}-{mode}', f'{kind} · {mode_title}',
                                      (CAMERAS['wide'][1],CAMERAS[other][1]), paths))
        base=Path('data/phase2-nurec')/kind
        notes=visual['cases'][kind]
        fixed=record['fixed_action']
        scenes.append(f"""
<article class="case"><h3>{kind} · {e(NAMES[kind])}</h3>
<p>{e(notes['observations'])}</p>
<p>接管后 1 至 2.5 秒内，早刹和晚刹的实际平均车速分别为 {fixed['early_mean_speed_mps']:.2f} 和 {fixed['late_mean_speed_mps']:.2f} m/s。整个接管后区间，自车车体中心最大相差 {fixed['max_displacement_m']:.2f} 米。</p>
{''.join(replays)}
<p>{link(record['matched_comparison'],'相同位姿的编辑前后对照')} · {link(notes['event_comparison'],'晚刹首次接触时的三组画面对照')} · {link(base/'scene.json','三维对象和轨迹')} · {link(base/'launch.json','底片与复跑配置')}</p>
</article>""")
    return f"""
<section id="closed-loop"><h2>第二阶段 · NuRec 与 AlpaSim 闭环</h2>
<p>三类各一个 NuRec 场景，每个场景从同一接管时刻运行早刹、晚刹和实际 Edge 自主驾驶，合计 9 回合。AlpaSim 执行车辆动作后，由 NuRec 按新位姿直接渲染六台相机。基底来自 eval875，供本批验证编辑与闭环接口。</p>
<p>每行对应一个完整回合，左侧是前广角，右侧是另一台相机。每路共 93 帧、10 Hz，播放器时长 9.3 秒，开头 2.2 秒为预热。</p>
{table(['类别','驾驶方式','驾驶决策','距目标最小间距（m）','目标接触步数','原生任意碰撞','每路 RGB 帧','评分文件'],rows)}
<p>目标间距按自车与插入物在回放日志中的车体外框计算。两车场景的接触步数按各车分别统计后加总。原生碰撞分项覆盖所有交通参与者。早刹和晚刹用固定动作检验场景随车的状态更新，Edge 一列保留真实驾驶结果。</p>
{''.join(scenes)}
<details><summary>资产、时间与执行回执</summary>
<p>场景通过 NuRec 原生编辑 RPC 插入米制三维高斯资产。渲染和碰撞读取同一对象轨迹。狗在路上以 1.10 m/s 行走，按行进距离切换五个步态，六台相机共享相位。共享底片和资产通过只读路径使用，加载和编辑配置归任务包。</p>
<p>六台物理相机以 10 Hz 渲染，实际导出为 960 × 540 像素。新插入的静止车辆须显式传入相机请求。固定驾驶先在自车坐标系构造速度曲线，再用当前观测位姿变换到仿真坐标系，由同一个 AlpaSim 控制器执行。录制周车按原轨迹回放，碰撞评分依据对象外框接触。</p>
<p>{link('data/phase2-nurec/scenes.json','闭环场景索引')} · {link('records/phase2-acceptance.json','闭环验收与评分')} · {link('records/phase2-visual-review.json','画面复核')} · {link('records/phase2-media-verification.json','视频规格校验')} · {link('records/phase2-dlc-submission-r3.json','公共池任务单')} · {link('records/phase2-dlc-result.json','公共池执行回执')} · <a href="https://docs.nvidia.com/nurec/archives/26.10/nurec/use-ah-assets.html">NuRec 原生对象插入接口</a></p>
</details>
</section>"""


def ga2_section():
    scores = read('records/phase3-scores.json')
    review = read('records/phase3-review.json')
    rows = []
    clips = []
    for kind, name in NAMES.items():
        base = Path('data/phase3-ga2') / kind
        audit = read(base / 'audit.json')
        trace = audit['trace']
        if audit['status'] != 'PASS' or trace['termination'] != 'simulation_end':
            raise ValueError(f'Incomplete autonomous session for {kind}')
        prior = scores['Edge']['cases'][kind]
        current = scores['GA2']['cases'][kind]
        if current['rollout_id'].split('__')[-1] != audit['uuid']:
            raise ValueError(f'Mismatched evaluator output for {kind}')
        target = '接触' if audit['contact_steps'] else f"{audit['target_gap_m']:.2f} m"
        collision = '有' if float(audit['native']['collision_any']) else '无'
        rows.append((kind,cell_score(prior['score']),cell_score(current['score']),target,collision,
                     str(trace['decisions']),str(trace['processed']),link(base/'audit.json','验收记录')))
        pair = video_pair(f'ga2-{kind}', f'{kind} · GA2 自主驾驶',
                          ('前广角', CAMERAS[GA2_SIDE[kind]][1]), ga2_pair(kind))
        note = review['cases'][kind]
        sample = data_url(TASK / note['comparison'], 'image/png')
        clips.append(f"""
<article class="case"><h3>{kind} · {e(name)}</h3>
<p>{e(note['description'])}</p>
{pair}
<details><summary>同一帧的 Harmonizer 处理前后对照 · {e(note['caption'])}</summary>
<figure><figcaption>左侧为输入，右侧为输出。两侧使用同一时刻、同一机位的渲染结果。</figcaption>
<img class="full" loading="lazy" alt="{kind} 同帧处理前后对照" src="{sample}"></figure></details>
<p>{link(base/'edge/six-camera-review.jpg','六路关键帧')} · {link(base/'edge/validation.json','逐时刻间距和位姿')}</p></article>""")
    return f"""
<section id="ga2"><h2>第三阶段 · GA2 与单帧 Harmonizer</h2>
<p>{e(review['conclusion'])}</p>
<p>每场左侧是前广角，右侧是可见插入物的侧向相机。完整回放含 2.2 秒预热，观看提示以播放器起点计时。</p>
{table(['类别','上次 Edge 场景分','GA2 场景分','GA2 距插入物最近','任意碰撞','自主决策','处理图像数','记录'],rows)}
<p>场景分由团队版 AlpaSim Evaluator 对两批日志统一计算，范围为 0 至 1。最近距离按插入物与自车的外框计算，任意碰撞还包括原录制车辆。上次使用原始 Edge、种子 20261121，这次使用 GA2、种子 20261122，并开启单帧 Harmonizer。两次驾驶成绩的差异同时受这三项变化影响。</p>
{''.join(clips)}
<details><summary>运行设置与复核入口</summary>
<p>使用 GA2（g2v2，第 9 轮）及其训练评分器，每次从 64 条候选中选一条送入控制器。三个场景共用一张卡依次运行，每场从原接管点前 2.2 秒开始，六台相机各输出 93 帧。逐帧对齐处理记录和驾驶器收到的图像时间戳，并检查模型返回和仿真终止状态。</p>
<p>{link('code/phase3/run.sh','启动入口')} · {link('code/phase3/render.py','渲染与同帧取样')} · {link('code/phase3/audit.py','验收与评分')} · {link('records/phase3-scores.json','两组原生评分')} · {link('work/phase3-ga2/R-4/background-contacts.json','R-4 碰撞时刻与对象')} · {link('records/phase3-review.json','视觉复核')}</p></details></section>"""


def render():
    cases=read('inputs/scenes.json')
    acceptance=read('records/edge-acceptance.json')
    visual=read('records/visual-review.json')
    packets=read('data/train/index/manifest.json')
    smoke=read('work/vace-smoke/04_world_fixed_stop_signal.json')
    if acceptance['status']!='PASS' or visual['status']!='PASS':
        raise ValueError('Report requires visual and real Edge training acceptance')
    if len(cases)!=3 or len(packets)!=3 or len(acceptance['cases'])!=3:
        raise ValueError('Expected one result per event class')
    expert_figure = data_url(REPORT/'figures/expert-trajectories.png', 'image/png')
    media_evidence=read('records/report-media-verification.json')
    ga2=ga2_section() if (TASK/'records/phase3-scores.json').is_file() else ''
    if media_evidence['status']!='PASS' or len(media_evidence['videos'])!=(32 if ga2 else 26):
        raise ValueError('Incomplete report streams')

    core=[]; videos=[]; expert=[]; training=[]; sources=[]
    pairs=offline_pairs()
    for case, packet, edge in zip(cases,packets,acceptance['cases'],strict=True):
        kind=case['event']['kind']; chosen=case['selected']
        if not case['token']==packet['sample_token']==edge['sample_token']:
            raise ValueError('Inconsistent acceptance identities')
        verdict=visual['cases'][kind]
        edited=[key for key,v in packet['views'].items() if v['model_generated']]
        pdm=read(f'records/pdm-{kind}.json'); values=pdm['metrics'][pdm['selected']]
        core.append((kind,e(NAMES[kind]),str(len(edited)),e(ACTIONS[kind]),
                     f"{chosen['min_edit_margin_m']:.2f}",cell_score(values['pdm_score']),'通过'))
        source=pdm['metrics']['original']; baseline=pdm['metrics']['pdm_closed']
        expert.append((kind,cell_score(source['pdm_score']),cell_score(baseline['pdm_score']),
                       cell_score(values['pdm_score']),str(int(values['time_to_collision_within_bound'])),
                       str(int(values['lane_keeping'])),f"{chosen['peak_accel_mps2']:.2f}",
                       link(f'records/pdm-{kind}.json','全部分项')))
        training.append((kind,'6',str(edge['image_count']),'20','64',
                         f"{edge['loss']:.4f}",f"{edge['expert_grad_norm']:.4f}",str(edge['expert_gradient_tensors'])))
        choices=[]
        for cam in edited:
            v=packet['views'][cam]
            choices.append(link(v['vace_receipt'],f"{cam} / {v['seed']}"))
        comparisons=[video_pair(f'edited-{kind}-{cam}', f'{view_name} · {cam}',
                                ('原版','最终编辑版'), paths)
                     for category,cam,view_name,paths in pairs if category==kind]
        videos.append(f"""
<article class="case" id="case-{kind}">
  <h3>{kind} · {e(NAMES[kind])}</h3>
  <p>{e(verdict['observations'])}</p>
  <p class="muted">{e(verdict['crossview'])}</p>
  {''.join(comparisons)}
  <details><summary>实际编辑镜头与种子</summary><p>{' · '.join(choices)}</p></details>
</article>""")
        sources.append((kind,e(case['token']),e(case['log']),str(case['t0_us']),
                        link(f'data/scene/{kind}/actors.json','对象三维轨迹')))

    header=['类别','插入事件','编辑物理镜头数','专家动作','距插入物最小间距（m）','4 s PDM','Edge 验收']
    detail_header=['类别','原实车轨迹','PDM-Closed','选中专家','专家 TTC','专家车道保持','峰值加速度（m/s²）','证据']
    training_header=['类别','相机槽','历史图像','历史位姿','未来位姿','训练 loss','动作梯度范数','动作梯度张量']
    src_header=['类别','Token','原日志','决策时间（µs）','对象状态']
    loss_mem=acceptance['peak_allocated_bytes']/2**30
    closed_loop=closed_loop_section()
    closed_loop_nav='<a href="#closed-loop">NuRec 闭环</a>' if closed_loop else ''
    if ga2:
        closed_loop_nav+='<a href="#ga2">GA2 与 Harmonizer</a>'
    heading='三类长尾事件的六视角合成与闭环验证' if closed_loop else '三类长尾事件的六视角训练样本'
    closed_loop_intro=(' 在三条独立 NuRec 场景上另完成九回合六视角闭环，'
                       '覆盖固定早刹、晚刹和实际 Edge 自主驾驶。' if closed_loop else '')
    if ga2:
        closed_loop_intro+=' 第三阶段在相同场景中增加三次开启 Harmonizer 的 GA2 自主驾驶。'
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第一批 · {heading}</title>
<style>
:root{{color-scheme:light;--ink:#18343d;--text:#294753;--muted:#566b74;--line:#dce7e8;--paper:#f3f7f8;--accent:#08736b}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--text);font:16px/1.72 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}}
header{{padding:2.4rem 2.7rem;background:#143740;color:#effafa;border-radius:18px}} main{{margin-left:221px;padding:2.2rem 3rem;max-width:1355px}}
nav{{position:fixed;left:0;top:0;bottom:0;width:221px;background:#10303a;padding:2rem 1.25rem;color:#ecf4f4;overflow-y:auto}}
nav strong{{display:block;margin:.2rem .8rem 1rem}} nav a{{display:block;padding:.4rem .8rem;margin:.17rem 0;color:#e8f6f7;text-decoration:none;border-radius:8px}}
nav a:hover{{background:#2d565e}} h1{{color:#fff;font-size:clamp(1.9rem,4vw,3.4rem);margin:.1rem 0 .6rem;line-height:1.16}}
h2,h3{{color:var(--ink);line-height:1.3}} h2{{margin:0 0 1rem;font-size:1.5rem}} h3{{margin-top:.1rem;font-size:1.15rem}}
section{{margin:1.45rem 0;padding:1.65rem 1.8rem;background:#fff;border:1px solid var(--line);border-radius:14px;scroll-margin-top:1rem}}
p{{margin:.6rem 0 1rem}} header p{{margin-bottom:0;max-width:48rem}} a{{color:var(--accent)}} .muted,figcaption{{color:var(--muted);font-size:.94rem}}
.stats{{display:flex;gap:1rem;margin:1rem 0}} .stat{{flex:1;padding:.8rem 1rem;background:#edf7f5;border-radius:10px}}
.stat b{{display:block;color:var(--accent);font-size:1.65rem;line-height:1.2}} .scroll{{overflow-x:auto;margin:1rem 0}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}} th,td{{text-align:center;padding:.58rem .63rem;border-bottom:1px solid var(--line)}}
th{{background:#f1f5f6;color:var(--ink);font-size:.88rem}} .long{{text-align:left}} td{{font-size:.91rem}}
.case{{margin-top:1.5rem}} .case + .case{{border-top:1px solid var(--line);padding-top:1.3rem}} .full{{display:block;width:100%;border-radius:9px}}
.video-pair{{margin:1rem 0;padding:.75rem;background:#f4f8f8;border:1px solid var(--line);border-radius:10px}}
.pair-heading{{display:flex;align-items:center;justify-content:space-between;gap:.6rem;color:var(--ink)}}
.pair-play{{font:inherit;font-size:.85rem;color:#fff;background:var(--accent);border:0;border-radius:6px;padding:.3rem .6rem;cursor:pointer}}
.pair-players{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:clamp(.35rem,1.4vw,.85rem)}}
.pair-players figure{{margin:.4rem 0 0;min-width:0}} .pair-players figcaption{{margin-bottom:.25rem}}
.pair-players video{{display:block;width:100%;aspect-ratio:16/9;background:#0d2026;border-radius:6px}}
details{{border-top:1px solid var(--line);padding:.6rem 0}} summary{{color:var(--ink);cursor:pointer}} figure{{margin:1rem 0}} code{{font-size:.9em;color:#355b65}}
@media(max-width:960px){{main{{padding:1.1rem;margin-left:173px}}nav{{width:173px}}section{{padding:1.25rem}}}}
@media(max-width:650px){{nav{{position:static;width:auto;padding:.8rem;display:flex;flex-wrap:wrap;gap:.35rem}}nav strong{{flex-basis:100%;margin:0 .6rem}}nav a{{font-size:.82rem;margin:0;padding:.2rem .6rem}}main{{margin:0;padding:.7rem}}header{{padding:1.45rem}}}}
</style>
</head>
<body>
<nav aria-label="报告目录"><strong>世界模型合成数据</strong>
<a href="#summary">本批结果</a><a href="#views">原版与编辑版</a><a href="#expert">专家轨迹</a>
<a href="#training">Edge 训练验收</a>{closed_loop_nav}<a href="#audit">复核入口</a></nav>
<main>
<header><div>2026 年 12 月 11 日 · 第一批</div>
<h1>{heading}</h1>
<p>以真实 nuPlan 行车片段为底片，合成配送机器人、狗横穿和两车斜停占道。每条样本的图像输入与 6.4 秒专家轨迹均已通过 Alpamayo 2 Edge g2 的训练读取和反向传播。{closed_loop_intro}</p></header>
<section id="summary"><h2>本批结果</h2>
<div class="stats"><div class="stat"><b>3</b>条训练样本</div><div class="stat"><b>6</b>个相机槽／条</div><div class="stat"><b>64</b>个专家位姿／条</div></div>
{table(header,core,(1,3))}
<p>一次 VACE 调用生成一个物理镜头的 57 帧。四路实际编辑画面加十一条保留的物理原片，组成三组五机位。三路前长焦按前广角标定裁出。训练视频从 −7 秒到决策时刻，随后用几何状态描述对象和专家动作。模型在 NAVSAFE 上的效果增益需要训练后的对照实验。</p>
<p>{link('data/train/index/TRAIN.json','训练索引')} · {link('data/train/index/manifest.json','输入、标定与曝光清单')} · {link('PLAN.md','任务方案')}</p>
</section>
<section id="views"><h2>第一阶段 · 原版与最终编辑版</h2>
<p>四个实际编辑并入选的物理视角，每行左侧为同一视角的原始底片，右侧为入选成片。每路完整保留 57 帧，以 8 Hz 播放。{link('records/projected-camera-coverage.json','实际共视覆盖')}</p>
{''.join(videos)}
<details><summary>参考外观</summary><p>{link('inputs/references/manifest.json','参考图及校验值')}</p>
<p>配送机器人用一张 CC0 照片裁剪作为参考。狗和两辆车来自团队已有参考图。车辆、狗和机器人的位置由统一轨迹、体型及相机内外参计算。<a href="https://commons.wikimedia.org/wiki/File:Starship_Technologies_delivery_robot.jpg">机器人照片原页</a></p></details>
</section>
<section id="expert"><h2>专家轨迹</h2>
<p>原实车轨迹与三个新增事件分别有几何冲突。按让行或绕行动作生成候选，通过全程扫掠车体检查和 NAVSIM 回放选择新标签。几何检查每 50 毫秒一次，覆盖未来 6.4 秒和原周车。PDM-Closed 提供 4 秒参照。NAVSIM v2 的原生评分关闭了真人轨迹罚分豁免。评分场景将狗与机器人按行人类交通参与者回放，使用各自的真实设定尺寸。</p>
<figure><img loading="lazy" class="full" src="{expert_figure}" alt="专家与原轨迹的平面位置和速度">
<figcaption>绿色为选中专家轨迹，虚线为原实车轨迹，橙色为插入物。右侧是两种驾驶动作的速度。</figcaption></figure>
{table(detail_header,expert)}
<p>事故车样本的车道保持分项按原路线中心线计算，借道离开原中心线时为 0。该轨迹的可行驶区、碰撞、行驶方向、信号灯和 TTC 分项通过。单个决策点缺少跨时刻舒适度，因此表中记录单场景 PDM 分项及分数。</p>
</section>
<section id="training"><h2>Edge 训练验收</h2>
{table(training_header,training)}
<p>沿用 g2 的图像、历史轨迹、导航和未来轨迹监督。每条样本独立前向及反向，核对相机 ID、时间及标签与源专家轨迹的一致性。DSW 峰值分配显存 {loss_mem:.1f} GiB。Loss 和梯度用于验证训练链路。加载时将 <code>data.train_dataset.index_dir</code> 指向本任务的 <code>data/train/index</code>。</p>
<p>{link('records/edge-acceptance.json','真实合成输入验收回执')} · {link('code/edge_smoke.py','训练冒烟入口')} · {link('code/package_edge.py','训练数据装配')}</p>
</section>
{closed_loop}
{ga2}
<section id="audit"><h2>复核入口</h2>
<p>三个片段来自 Edge NAVSIM TRAIN，按采集 session 与 TUNE、NAVTEST、NAVHARD 及 NAVSAFE 的 280 份测试清单核对排重。NAVSAFE 清单只参与排重。场景编辑使用 taoweirun 的直接 RGB VACE 480p 第 1000 步权重。共享文件以只读方式引用。</p>
{table(src_header,sources,(2,))}
<details><summary>计算及复现</summary>
<p>DSW 已知场景冒烟在权重加载完成后用时 {smoke['seconds']/60:.1f} 分钟，严格校验 {smoke['load']['key_count']} 个权重键。DLC 使用一个 16 卡公共池任务，每卡推理一个镜头条件与种子。四个种子供成片挑选，训练索引只收录最终三条样本。</p>
<p>{link('records/dlc-submission.json','DLC 任务单')} · {link('records/dlc-start.json','节点领取回执')} · {link('records/dlc-vace','逐卡推理日志')} · {link('records/source-disjointness.json','排重记录')} · {link('inputs/scenes.json','几何和候选清单')} · {link('inputs/vace-all.jsonl','实际 VACE 输入')} · {link('code/run.sh','可复查入口')} · {link('records/visual-review.json','视觉检查记录')} · {link('records/report-media-verification.json','嵌入视频校验')}</p>
</details>
</section>
</main>
<script>
for (const pair of document.querySelectorAll('.video-pair')) {{
  const button = pair.querySelector('.pair-play');
  const players = [...pair.querySelectorAll('video')];
  const refresh = () => {{
    button.textContent = players.some(video => !video.paused) ? '一起暂停' : '一起播放';
  }};
  for (const video of players) {{
    for (const type of ['play', 'pause', 'ended']) video.addEventListener(type, refresh);
  }}
  button.addEventListener('click', () => {{
    if (players.some(video => !video.paused)) {{
      players.forEach(video => video.pause());
      return;
    }}
    const time = players[0].ended ? 0 : players[0].currentTime;
    for (const video of players) {{
      video.currentTime = time;
      video.play().catch(refresh);
    }}
  }});
}}
</script>
</body></html>
"""


if __name__=='__main__':
    text=render()
    target=REPORT/'report.html'
    temporary=target.with_suffix('.tmp')
    temporary.write_text(text,encoding='utf-8')
    temporary.replace(target)
