"""Regenerate this task's single HTML report from scoped receipts. No shared-data writes."""
import datetime,html,json,os,shutil,sys,re,urllib.parse
from pathlib import Path
from catalog import ROOT,write
from summary import summarize
out=ROOT.parent/'doc/work-output'/ROOT.name
out.mkdir(exist_ok=True,parents=True)
def read(k):return json.loads((ROOT/k).read_text())
def link(p,t):
    path=ROOT/p
    assert path.exists(),p
    return '<a href="'+os.path.relpath(path,out)+'">'+t+'</a>'
def generate():
    current=summarize();write(ROOT/'receipts/current.json',current)
    covered=current['coverage'];staged=current['staged_source_bytes'];total=current['expected_bytes']
    dt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    published=(ROOT/'receipts/released.json').exists()
    release=read('receipts/released.json') if published else None
    status=('全量已发布' if release['full'] else '首版已发布 · 部分三维资产') if published else '首版验收中'
    delivery=('团队盘可用 NAVTRAIN '+format(release['scenes']['navtrain'],',')+' 场、NAVTEST '+format(release['scenes']['navtest'],',')+' 场。' if published else '首版使用暂停下载前已校验的文件。')
    scope=read('receipts/initial-existing.json')
    overlap=read('receipts/existing-coverage.json') if (ROOT/'receipts/existing-coverage.json').is_file() else None
    qa=read('receipts/release-qa.json') if published else None
    official=qa['official']['counts'] if qa else {}
    source_target=scope['source_bytes'] if not published else qa['downloaded_bytes']
    stage_size=min(source_target,staged)
    summary=''
    if qa:
        summary=f'''<article id="use"><h2>从团队盘开始使用</h2>
        <p>在有真武运行时和团队挂载的环境中，从自己的工作目录运行。第一个命令检查设备，第二个命令检查经过实跑的 NAVTEST 起点。结果和缓存保存在调用方目录下。</p>
        <pre>export WE=/mnt/data/WorldEngine
export WE_WORK="$PWD/we-work"
"$WE/bin/we" check
"$WE/bin/we" inventory navtest --token ddc1271ea57154bc</pre>
        <p>入口 <code>/mnt/data/WorldEngine/README.md</code> 包含单场驾驶、批量清单、评价和 BWM 示例。清单中 <code>available</code> 表示有已安装的场景包和三维资产，<code>eligible</code> 还会判断驾驶步数。</p>
        <div><table><tr><th>官方划分</th><th>可用起点</th><th>完整划分</th><th>覆盖率</th></tr>
        {''.join(f'<tr><td>{title}</td><td>{official[k]:,}</td><td>{full:,}</td><td>{100*official[k]/full:.2f}%</td></tr>' for k,title,full in [('train','NAVTRAIN 训练',85109),('val','NAVTRAIN 验证',18179),('test','NAVTEST',12146)])}</table></div>
        <p>首版实测从正式路径启动，闭环导出 128 张图。v1.1 的 3 个窗口和 v2.2 的 5 个窗口与开发目录逐项相同。地图、日志、数据库沿用原有团队挂载和读权限。本次只验收可运行性和评价一致性。受三维资产覆盖限制，当前可用起点不能代表完整划分。{link('receipts/release-qa.json','发布清单')} · {link('receipts/team-test.json','正式路径实测')} · {link('stage/README.md','使用说明')}</p></article>'''
    audit=''
    if overlap:
        audit=f'''<p>首版的主目录共 {overlap['total_original']:,} 个起点，包括 {overlap['official']['train']:,} 个 NAVTRAIN 训练起点和 {overlap['official']['test']:,} 个 NAVTEST 起点。另有 {overlap['failures_pack']} 个失败子包起点，其中 {overlap['overlap']} 个已在主目录，另外 {overlap['extra']} 个只能通过失败子包使用。计入该包并去重后总计 {overlap['with_failures_total']:,} 个起点。{link('receipts/existing-coverage.json','按编号去重')}</p>'''
    if (ROOT/'receipts/inventory-final.json').is_file():
        inv=read('receipts/inventory-final.json')
        audit+=f'''<p>逐场检查发布文件及索引。至少可执行 12 步的场景中，NAVTRAIN 有 {inv['navtrain']['max12']:,} 个，NAVTEST 有 {inv['navtest']['max12']:,} 个。预制场景包里共有 {inv['usable_packed_entries']:,} 条记录能找到匹配的重建资产，可能与原始场景重叠。{link('receipts/inventory-final.json','场景核对')}</p>'''
    materials=''
    for key,name in [('receipts/release-sample.json','正式盘抽检'),('receipts/team-original-scores.json','原始场景复评'),('receipts/part009-live.json','新增分片实测'),('receipts/initial-existing.json','首版源文件'),('receipts/released.json','团队入口验收'),('receipts/inventory-final.json','发布场景检查'),('work/bwm-team-preview/accepted.json','独立 BWM 复测'),('work/batch-team-preview/accepted.json','批量断点复测'),('tests/from_team.sh','实际运行脚本')]:
        if (ROOT/key).exists():materials+=link(key,name)+'　'
    counts={s:0 for s in covered}; sizes={s:0 for s in covered};seen=set()
    repaired={}; recovered=set(); changes=set()
    for file in (ROOT/'receipts/scenes').glob('*.json'):
        d=json.loads(file.read_text())
        assert not d['failed'] and d['expected']==d['built'] and not (set(d['files']) & seen)
        seen.update(d['files']);counts[d['split']]+=d['built'];sizes[d['split']]+=d['bytes']
        for t,r in d['files'].items():
            gaps=r.get('nuplan_recovered_frames',[])
            if gaps:
                repaired[t]=gaps
                recovered.update(x['token'] for x in gaps)
                changes.update(x['token'] for x in gaps if not x.get('commands_agree'))
    def row(k,label,n,full):
        c=covered[k]
        amount=f"{counts[k]:,}" if k!='navtest_failures' else '官方子集包'
        return f"""<tr><td>{label}</td><td>{c['parts']} / {n}</td><td>{c['complete_units']:,} / {c['configs']:,}</td><td>{c['eligible']:,} / {full:,}</td><td>{c['mapped']:,}</td><td>{amount}</td></tr>"""
    example=ROOT/'work/first-drive-r3/openscene_format/sensor_blobs/7c671bdbab7d5011/CAM_F0/068ef59f4b2b5241-000.jpg'
    if not (out/'camera.jpg').exists():shutil.copyfile(example,out/'camera.jpg')
    s=read('receipts/bwm-smoke.json')
    vel=read('receipts/velocity.json')
    pairs=read('work/long-scores/v2.json')['adjacent']
    facts=read('receipts/download-window.json')
    stats=[read(f'receipts/parity-v{v}.json') for v in (1,2)]
    def metric(d):
        return f"<tr><td>NAVSIM {'v1.1' if d['version']==1 else 'v2.2'}</td><td>{len(d['token'])}</td><td>{len(d['metrics'])-1}</td><td>{d['ec_pairs']}</td><td>{max(d['diff'].values()):.2e}</td></tr>"
    packs=[json.loads(p.read_text()) for p in sorted((ROOT/'receipts/packs').glob('*.json'))]
    packrows=''.join('<tr><td>'+x['source'].split('/')[-3]+' / '+x['source'].split('/')[-2]+'</td><td>'+str(x['count'])+'</td><td>'+str(len({z['anchor'] for z in x['ids'].values()}))+'</td><td>'+str(x['matches'].get('via_config',0))+'</td></tr>' for x in packs)
    if qa:
        packrows=''.join(f'<tr><td>{html.escape(x["source"].split("/")[-3]+" / "+x["source"].split("/")[-2])}</td><td>{x["count"]:,}</td><td>{len(set(z["anchor"] for z in x["ids"].values())):,}</td><td>{qa["pack_entries"]["--".join(x["source"].split("/")[-3:-1])]:,}</td></tr>' for x in packs)
    title='WorldEngine 闭环仿真设施'
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f0f4f5;color:#132c36;font:16px/1.8 system-ui,sans-serif}}nav{{position:fixed;inset:0 auto 0 0;background:#092937;color:#b5d0da;width:218px;padding:46px 25px}}nav a{{display:block;color:#dfeefa;padding:10px 0;font-size:14px}}nav b{{display:block;letter-spacing:4px;color:#8ce4d5;font-size:21px;margin-bottom:32px}}main{{max-width:1190px;margin-left:218px;padding:40px 5vw}}article,header{{padding:28px 32px;border-radius:14px;background:white;margin-bottom:24px;box-shadow:0 3px 18px #26465308}}header{{background:#103e50;color:white}}h1,h2{{line-height:1.4;margin:10px 0 16px}}h1{{font-size:clamp(27px,3vw,42px)}}h2{{font-size:23px}}small,figcaption{{font-size:13px;color:#526b77}}header small{{color:#95e3d7}}a{{text-decoration:none;color:#006d76}}a:hover{{text-decoration:underline}}div{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}}td,th{{padding:11px 9px;text-align:center;border-bottom:1px solid #dce8eb;font-variant-numeric:tabular-nums}}td:first-child,th:first-child{{text-align:left}}th{{background:#e4f2f1}}figure{{margin:0}}img{{display:block;width:100%;border-radius:8px}}summary{{cursor:pointer;font-weight:600}}code{{overflow-wrap:anywhere}}pre{{overflow:auto;padding:18px;background:#092937;color:#ddf6ed;border-radius:10px;font-size:14px;line-height:1.8}}progress{{width:100%;accent-color:#00b9a0}}@media(max-width:850px){{nav{{position:static;width:100%;padding:14px}}nav b,nav a{{display:inline;margin-right:10px}}main{{margin:0;padding:12px}}article,header{{padding:18px}}}}</style>
    <nav><b>TRACE</b><a href="#overview">01　交付状态</a>{('<a href="#use">　　 快速开始</a>' if published else '')}<a href="#coverage">02　真实覆盖</a><a href="#render">03　闭环渲染</a><a href="#scoring">04　两版评价</a><a href="#behavior">05　行为生成</a><a href="#review">06　证据与复查</a></nav>
    <main><header id="overview"><small>TRACE　/　研究基础设施　　 {status}</small><h1>{title}</h1>
    <p>真武 810E 已验证真实场景的八相机闭环、反应式周车和 BWM 变体回放。{delivery}</p>
    <progress value="{stage_size}" max="{source_target}"></progress><small>本次交付已读回 {stage_size/1e9:,.2f} / {source_target/1e9:,.2f} GB 源包　·　占规划全量 {100*stage_size/total:.2f}%　·　北京时间 {dt}</small></header>
    {summary}
    <article id="coverage"><h2>同一套三维资产可以支持多少个场景？</h2>
    <p>三维重建单元保存可见的道路、建筑与车辆，仿真场景指定开始时刻、周车运动和信号灯。实测同一单元的四个起点可以分别构建 24、23、22、21 帧场景。配置覆盖给出候选范围，最后一列只统计转换并读回校验的场景。</p>
    <div><table><tr><th>集合</th><th>压缩分片</th><th>已校验单元</th><th>上游配置覆盖</th><th>资产映射场景</th><th>已转换</th></tr>{row('navtrain','NAVTRAIN',129,103288)}{row('navtest','NAVTEST',15,12146)}{row('navtest_failures','NAVTEST 失败子集',3,729)}</table></div>
    <p>上游的全部配置可匹配 85,091 / 85,109 个训练起点及 18,179 / 18,179 个验证起点。实际可用数量取决于已安装的三维资产。缺失的 18 个编号已单列。失败子集的 729 个起点全部属于 NAVTEST，不能重复加总。其 290 个单元中只有 59 个与 NAVTEST 同名，因此保留独立目录。</p>{audit}<details><summary>官方预制场景包与重建目录的对应关系</summary><p>共 12,862 条预制场景记录，去重得到 7,800 个起点。8,182 条需按配置映射到重建单元。NAVTEST 失败子包实际包含 288 条可加载记录。各包起点相互重叠，同一原始起点还可能有多个增强变体。此处记录总数与 NAVTRAIN 重建单元数恰巧相同，二者统计对象不同。</p><div><table><tr><th>上游包</th><th>记录数</th><th>包内起点数</th><th>{'匹配已安装资产' if qa else '配置映射'}</th></tr>{packrows}</table></div><p>{link('receipts/packs','逐包索引')} · {link('receipts/packs-summary.json','去重汇总')}</p></details>
    <details><summary>OpenScene 缺帧及对照检查</summary><p>已校验的场景中，{len(repaired):,} 个场景涉及 {len(recovered):,} 个缺失帧。仿真按同一帧编号从 nuPlan 读取原始位置、目标框和交通灯，维持原采样时序。仅沿用同日志相机标定及相邻导航指令。其中 {len(changes):,} 帧无法用相同的前后导航指令互相印证。相机图由仿真渲染，原始基准评价继续用原始日志和缓存。</p>
    <p>在首次发现缺帧的日志中留出 52 帧，重取 4,445 个框和 470 条信号灯记录，与 OpenScene 逐项对照，位置与朝向最大误差低于 1e-10，灯态全部一致。{link('tests/check_recovery.py','对照代码')} · {link('receipts/diagnoses/recovery-test.json','对照结果')}</p></details></article>
    <article id="render"><h2>真武上能否连续驾驶并导出图像？</h2><figure><img src="camera.jpg" alt="真实 NAVTRAIN 路口的 SimEngine 前向相机渲染"><figcaption>原样导出的 CAM_F0 画面，场景 7c671bdbab7d5011。车辆边界与远景存在局部模糊。</figcaption></figure>
    <p>NR 模式的自定义恒速规划器跑完 8 步，含初始历史在内共 12 帧、96 张图。两场 R 模式批处理均生成原生评分，第二次启动跳过两个已完成回合。BWM 生成的一个回合有 5 帧初始历史，执行 8 步后导出 104 张图。新版目录还用清单自动选出两个起点，各运行 8 步并导出 96 张图，重跑时两场均命中完成记录。以上均为 DSW 单卡实测，不能据此推算 16 卡性能。</p></article>
    <article id="scoring"><h2>新的评价入口能否复现原来的分项？</h2><p>对三个相邻 NAVTEST 起点，固定 20261122 和相同的 4 秒轨迹，从原始元数据重建输入，并与 Alpamayo 当前评分入口读既有缓存的结果比较。下表显示所有分项和总分的最大绝对误差，尺度为 0 到 1。</p>
    <div><table><tr><th>协议</th><th>样本</th><th>分项数</th><th>跨帧配对</th><th>最大绝对误差</th></tr>{''.join(metric(x) for x in stats)}</table></div>
    <p>从团队正式路径复评相同的三个原始起点，两版各列分数与开发目录结果一致，v2.2 得到相同的两对相邻帧。另在 12 步闭环测试中，v1.1 有 3 个完整评价窗口，v2.2 有 5 个完整窗口，得到 {len(pairs)} 对跨帧 EC。本次恒速直行示例驶出可行驶区域，两个版本均给出零分。闭环采用真实执行历史和录制周车，按回合配对，不使用原日志人驾豁免。原生回合成绩、闭环局部轨迹评分与官方 NAVSIM 基准各自单列。另在同一真实红灯场景改变轨迹，保持直行时 TLC 为 0，减速停住时为 1，驶离道路时 DAC 由 1 变为 0。</p></article>
    <article id="behavior"><h2>为什么 BWM 原先生成的变体会被拒绝？</h2><p>检查 5 条日志共 {sum(x['direct'][0] for x in vel.values()):,} 个有效速度观测。将车身速度旋转到地图坐标后，与位置差分的各日志速度误差中位数从 5.93～12.89 m/s 降至 0.17～0.26 m/s。固定 3 个真实起点和同样的尝试上限，保留官方的运动、碰撞和可行驶区域检查，适配前通过 {sum(s['prior'].values())} 个变体，适配后通过 {s['variant_count']} 个。各组变体至少一辆周车的行驶路径发生变化。这组检查未估计全量生成成功率。</p></article>
    <article id="review"><h2>证据与复查</h2><p>{materials}</p><p>{link('PLAN.md','任务范围')} · {link('NOTES.md','运行记录')} · {link('stage/README.md','使用说明')} · {link('receipts/current.json','覆盖回执')} · {link('receipts/selected.json','下载清单')} · {link('receipts/navtrain-missing.json','缺失编号')}</p>
    <details><summary>数据、代码和对照实验</summary><p>上游 <a href="https://github.com/OpenDriveLab/WorldEngine/tree/bd2b67e81b650bc369df2717fc299ac7f66226ae">WorldEngine 代码</a> · <a href="https://huggingface.co/datasets/OpenDriveLab/WorldEngine/tree/57a85dcd4fbc9aa6b40d019379afe794d9363d9d">数据发布版本</a> · {link('receipts/logs.json','原始日志')} · {link('receipts/upstream.json','上游文件哈希')}</p>
    <p>{link('code/catalog.py','配置核对')} · {link('code/stream.py','下载')} · {link('code/unpack.py','解包')} · {link('code/build_part.py','转换')} · {link('stage/tools/drive.py','闭环')} · {link('stage/evaluation/score.py','评分')} · {link('tests/score_parity.py','评分对照')}</p>
    <p>{link('receipts/parity-v1.json','v1.1')} · {link('receipts/parity-v2.json','v2.2')} · {link('receipts/frames-first-drive-r3.json','图像检查')} · {link('receipts/velocity.json','速度核对')} · {link('receipts/bwm-smoke.json','BWM 结果')} · {link('receipts/scenes','逐片场景回执')}</p>
    <p>首版来自已完成 SHA-256 校验的 28 个源文件。三维资产包括 NAVTRAIN 001、129，NAVTEST 001～009、015 及失败子集全部三片。NAVTEST 第 010 片仅保留下载断点，未纳入首版。本次新增转换仅申请已授权节点的剩余 CPU，未占用 DLC GPU。{link('code/verify_release.py','校验规则')} · {link('code/publish.py','发布步骤')}</p></details></article></main></html>"""
    for ref in re.findall(r'(?:href|src)="([^"]+)"',page):
        if not ref.startswith(('#','https:')):assert (out/ref).exists()
    temp=out/'report.new';temp.write_text(page);temp.chmod(0o644);temp.replace(out/'report.html')
    (out/'camera.jpg').chmod(0o644);out.chmod(0o755)
    print(dt,staged,counts)
if __name__=='__main__':generate()
