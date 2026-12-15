"""Render one offline report from acceptance data. No writes outside the report directory."""
from pathlib import Path
import json,html
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads((root/p).read_text())
a=read('checks/acceptance.json');assert a['status']=='PASS'
e=a['eval_fast'];s=a['eval_serial'];m=a['mine_fast']
assert e['native_avg']==s['native_avg'] and e['episodes']==80 and m['retained']==340
jobs=read('checks/jobs.json')
wall={r['name']:r['seconds'] for r in jobs}
out=root.parent/'doc/work-output'/root.name;out.mkdir(exist_ok=True,parents=True)
def link(file,label):
    assert (root/file).exists(),file
    return f'<a href="../../../{root.name}/{file}">{label}</a>'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{c}</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def bar(label,value,maxval,unit='秒',color=''):
    return f'<div class="bar"><span>{label}</span><div><i style="width:{100*value/maxval:.1f}%;background:{color or "#087971"}"></i></div><b>{value:.2f} {unit}</b></div>'
cases=[('每卡单路',s,'eval16-serial'),('每卡四路',e,'eval16-02'),('同世界采集',m,'mine16-02')]
perf=table('16 卡配置|入口就绪¹|运行段|队列任务²|设备利用率³|单卡显存峰值|节点内存峰值',
           [(tag,f"{v['model_init_s']:.1f} s",f"{v['seconds']:.2f} s",f"{wall[key]:.2f} s",f"{v['util']:.1f}%",f"{v['peak_mib']/1024:.1f} GiB",f"{v['peak_ram']/1024:.1f} GiB") for tag,v,key in cases])
sweep=table('单卡双副本|有效决策|含评分耗时|决策/秒|每场等渲染|每场等驾驶|设备利用率',[(f"{v['lanes']} 路"+(' · 首轮' if i==0 else ''),v['plans'],f"{v['seconds']:.2f} s",f"{v['per_s']:.3f}",f"{v['wait_render']:.2f} s",f"{v['wait_drive']:.2f} s",f"{v['util']:.1f}%") for i,v in enumerate(a['dsw'])])
job_table=table('任务名 · 链接到节点记录|JobId|状态|优先级|总秒数',[(link('runs/we1215-'+r['name']+'/node.json',r['name']),r['node'].removesuffix('-master-0'),r['status'],r['priority'],f"{r['seconds']:.1f}") for r in jobs])
parts=[('recommend','日常配置'),('timing','整节点吞吐'),('cause','排查轨迹分歧'),('sample','逐决策采集'),('scaling','并发与瓶颈'),('audit','证据与复核')]
nav=''.join(f'<a href="#{key}">{i:02}　{label}</a>' for i,(key,label) in enumerate(parts,1))
links=[('README.md','使用说明'),('PLAN.md','研究范围'),('checks/acceptance.json','总验收'),('checks/jobs.json','队列回执'),('checks/eval-compare.json','渲染修正前后 · 评测'),('checks/mine-compare.json','渲染修正前后 · 采集'),('checks/dsw.jsonl','早期单卡扫描'),('checks/mix.jsonl','三模型与副本对比'),('manifests/navtest-80.txt','评测 80 起点'),('manifests/navtrain-16x8.txt','采集 128 起点'),('logs/paired-eval','单路与四路核对'),('logs/verify-mine16-02','340 个样本读回'),('checks/pixel.json','定帧复现'),('checks/jit-ab.json','正序复现'),('checks/jit-reverse.json','反序复现'),('logs/cpu-profile','CPU 初测'),('logs/lane-parity','车道逐次核验'),('logs/lane-profile','向量化复测'),('logs/replay','样本重新推理'),('logs/rescore1','V1 复评'),('logs/rescore2','V2 复评'),('checks/delete.json','样本删除测试'),('code/node.py','调度器'),('code/render.py','渲染服务'),('code/quaternions.py','按回合隔离'),('code/ga_driver.py','GA 外接驱动'),('code/windows.py','未来交通窗口'),('code/score_stream.py','异步评分'),('code/store.py','样本读写'),('ops/probe.py','顺序干预'),('ops/accept.py','验收聚合')]
evidence=''.join(link(path,label) for path,label in links)
report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TRACE · WorldEngine 闭环评测与低分采集</title>
<style>
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:#f3f6f6;color:#142e38;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:1320px;margin:auto;display:grid;grid-template-columns:216px minmax(0,1fr);gap:28px;padding:38px 24px}}nav{{position:sticky;top:36px;height:fit-content;padding:6px}}nav a{{display:block;padding:9px 0;color:#39565e;border-bottom:1px solid #d4e2e1}}nav b,small{{letter-spacing:.11em;font-weight:700}}nav b{{color:#087971}}article{{min-width:0}}
header,section{{padding:30px 36px;border-radius:18px;margin-bottom:20px}}header{{color:white;background:#103c45;border-top:6px solid #77d4ba}}header small{{color:#96e6d0}}section{{background:white;border:1px solid #dde8e6;scroll-margin-top:18px}}h1,h2,h3{{line-height:1.32;margin:12px 0 18px}}h1{{font-size:clamp(28px,4vw,42px)}}h2{{font-size:25px}}h3{{font-size:18px;margin-top:24px}}p{{margin:13px 0}}a{{text-decoration:none;color:#006d65}}a:hover{{text-decoration:underline}}.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:25px}}.stats div{{padding:14px;background:#1a4c55;border-radius:12px}}.stats b{{display:block;font-size:30px;color:#a4f1db}}.stats span{{font-size:14px}}
.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}}td,th{{padding:11px 10px;text-align:center;border-bottom:1px solid #e0e9e9}}th{{background:#eaf3f2;color:#38545e}}tr:hover td{{background:#f4faf8}}.tip,.caution{{padding:12px 18px;border-left:4px solid #087971;background:#eef8f6}}.caution{{border-color:#bb802e;background:#fff8eb}}.foot{{color:#526a70;font-size:14px}}.bar{{display:grid;grid-template-columns:105px 1fr 88px;align-items:center;gap:10px;font-size:14px;margin:12px 0}}.bar div{{background:#eef2f2;border-radius:8px}}.bar i{{display:block;height:14px;border-radius:8px}}.bar b{{text-align:right}}.evidence{{display:flex;flex-wrap:wrap;gap:8px;margin-top:15px}}.evidence a{{background:#ebf5f4;border-radius:8px;padding:6px 11px;font-size:14px}}summary{{cursor:pointer;color:#00746d;font-weight:700}}details{{margin:16px 0}}code{{font-size:14px;word-break:break-all}}@media(max-width:850px){{main{{display:block;padding:12px}}nav{{position:static}}nav a{{display:inline-block;margin:0 7px}}header,section{{padding:20px}}.stats{{grid-template-columns:1fr}}}}@media print{{main{{display:block;padding:0}}nav{{display:none}}section{{break-inside:avoid}}}}
</style><main><nav><b>TRACE / 2026.12.15</b>{nav}</nav><article>
<header><small>WORLDENGINE　 /　NR　 /　真武 810E</small><h1>闭环评测加速与低分决策采集</h1><p>以 GA2-EC 为主模型，按每卡四路仿真起步。评测使用跨卡队列，采集按三维重建单元调度。主种子 20261122。</p><div class="stats"><div><b>{s['seconds']/e['seconds']:.2f}×</b><span>80 场评测段吞吐</span></div><div><b>{m['plans']/m['seconds']:.2f}</b><span>16 卡每秒完成评分的决策</span></div><div><b>{m['retained']} / {m['plans']:,}</b><span>测试阈值下留存的决策</span></div></div></header>
<section id="recommend"><h2>01　日常配置</h2>
{table("16 卡用途|每卡仿真|每卡渲染|每卡驾驶副本|节点评分|调度单位",[("原生评测",4,2,2,"内置回合指标","一个起点"),("低分采集",4,1,2,"48 进程 · V2 验收","一个重建单元")])}
<p>每卡两个副本使用同一套权重。每条仿真独立维护自车、周车和上一帧计划。评测的 64 路独立补位。采集时每张卡只有一份三维世界，先在卡内接续该世界的起点，全部完成后再领取新世界。一个重建单元最多只给一张卡，清单中可并行的世界太少会限制卡数。</p>
<p class="tip">建议从 {link('README.md','任务包使用说明')} 进入。保留团队版原入口，未更改团队资产和下载状态。这里是短测选择的起始配置，模型规模、世界内起点数和存储负载都会影响最优并发。</p></section>
<section id="timing"><h2>02　80 场闭环评测快了多少</h2>
<p>同一批 NAVTEST 80 个不同重建单元，每场 8 次闭环规划。单路、四路均为修正后的任务版。两次均使用全部 16 张卡，单路每卡一套仿真、渲染、驾驶。四路包含增加渲染与驾驶副本的收益。</p>
{bar('单路运行段',s['seconds'],90,'秒','#608297')}{bar('四路运行段',e['seconds'],90)}
<p>4,400 张模型可用视角图像逐张哈希相等，640 次计划、自车轨迹和原生 CSV 所有分项逐场一致。两组原生分均值均为 <b>{e['native_avg']:.8f}</b>。四路运行时间降低 {(1-e['seconds']/s['seconds'])*100:.1f}%，计入进程启停后任务墙钟降低 {(1-wall['eval16-02']/wall['eval16-serial'])*100:.1f}%。各卡实际完成 4～6 场，首批以外有 16 场动态补位。</p>
{perf}
<p class="foot">¹ 从应用启动到服务就绪，含模型加载。运行段从服务就绪后开始，含资产加载、首次推理、评分和落盘。² 从计算池 STARTED 到终态，含退出和监控，不含排队。³ NVML 约每 0.35 秒采样，取运行段至最后一次驾驶结束的卡时平均。内存为节点 cgroup 采样峰值。</p>
<p class="caution">两次短测在不同的同型号节点完成。两组都低于 75% 的算力利用率目标。运行段不是纯稳态，也不能直接外推完整基准耗时。上游原入口只做了代表起点对照。</p></section>
<section id="cause"><h2>03　渲染顺序如何改变闭环结果</h2>
<p>定位到两个被 TorchScript 编译的四元数函数。运行时在跨场景复用过程中留下的执行状态会影响后续浮点结果。固定车身、周车和标定重复渲染，训练起点 <code>3d370cd4653f5e76</code> 的两种 JPEG 解码后有 11 个像素不同，最大通道差 1。该图在 GA 不使用的最早左后视角，未传导到此次驾驶。</p>
<p>更重要的反例是测试起点 <code>330af4c06f715d2d</code>。当它排在另一个世界后面，前视图第 8 帧开始分歧，原生分从 0.94341 变为 0.93533。交换世界处理顺序可在单卡复现。保留模型和重建资产，每回合为两个函数生成独立执行图后，正反顺序均复现独立起跑的目标图像。</p>
<p>修正前后的 80 场中 35 场计划改变，11 场原生评分行改变。两轮也调整了渲染并行度，不能将全部变化归因于单一机制。最终验收以修正后同版本单路和并发的配对为准。分数高低不用于选择渲染实现。</p></section>
<section id="sample"><h2>04　一次规划怎样成为训练样本</h2>
<p>模型每 0.5 秒输出未来 4 秒轨迹，仿真只执行前 0.5 秒。采集器保留四帧真实闭环历史，评分进程利用 NR 的已知未来交通评价整条提案。V1 需要 10 帧未来环境，V2 需要 8 帧。每次选一个版本，V2 在同一回合连续计算 EC 后再筛选。没有前一帧时移除 EC 权重。</p>
<p>评分与驾驶异步执行，最迟在该回合窗口收齐后决定保留哪些图像。以每路两个回合的总排队上限控制内存。未来交通只供评分，预测不能直接作为专家目标。原生闭环分和局部规划分分别记录。</p>
{table("核验|范围|结果",[("长轨迹对照","原入口 17 步的前 8 次规划","V1 最大误差 4.44 × 10⁻¹⁶，V2 为 0"),("整节点采集","16 个世界 × 8 起点 × 8 决策","1,024 次完整评分，16 次资产加载"),("跨设备配对","DSW 与 16 卡重叠 8 起点","64 次规划、画面、轨迹和评分一致"),("样本读回","340 个命中样本","逐图校验通过"),("独立复算","V1、V2 各一个归档，连续 7 次驾驶","复评分与重新推理均一致")])}
<p>以 <b>V2 分数 &lt; 0.8</b> 做存储压力测试，命中 340 次，占 33.2%。阈值不代表质量标准。调试版曾留存 341 次，修正后有 4 个起点的入选时刻改变。最终结果以 <code>we1215-mine16-02</code> 为准。样本来自官方 NAVTRAIN 训练成员。NAVTEST 只做性能和一致性验证。</p>
{bar('逐样本重复存',m['base_jpg']/1e9,2.1,'GB','#608297')}{bar('去重后 JPEG',m['jpg']/1e9,2.1,'GB')}
<p>同一回合只存一份相同图像，节省 {(1-m['jpg']/m['base_jpg'])*100:.1f}% JPEG 字节。含上下文归档共 {m['disk']/1e6:.1f} MB。在这批命中密度下，折合每万个样本 {m['disk']/m['retained']/1e5:.1f} GB，实际随场景、视角和相邻命中率变化。可按起点回收归档并保留分数。</p></section>
<section id="scaling"><h2>05　多加几路还值得吗</h2><p>DSW 在同一个世界用同一组 8 个起点扫描。双副本各档 64 个决策，命中 33 次，结果逐步一致。首轮包含首次评分、资产加载和编译，后面三档复用同一服务。</p>
{sweep}
<p>8 路在这次热测中最快，较 4 路吞吐仅多约 1.2%，且每场等待驾驶服务更长。每档仅一次热测，尚不能可靠排出这两个配置的稳态高低。16 卡只验证了四路采集。双副本与单副本的早期 4 卡分组试验各 16 场，用时 35.62 与 40.59 秒，属于选型参考。</p>
<p>单卡 CPU 回放中，最近车道原先逐条计算了 156,808 次距离。改为批量计算线段距离、保持首个最小值与稳定排序后，136 次查询与原算法逐一相等。剔除渲染和驾驶模型的分析用例从 8.65 秒降至 3.60 秒。评测从一组共享渲染增加到每卡两组后，平均每场等渲染时间从 10.30 降至 3.57 秒，期间也进行了执行图隔离。</p>
<p>采集最后一场驾驶在 {m['drive']:.2f} 秒结束，评分收尾与落盘继续了 {m['seconds']-m['drive']:.2f} 秒。下一步优先测地图预热和 CPU 评分的等待分布。32 与 48 个 CPU 进程来自不同调试版，缺少独立对照。仅验证 48 进程可用，未确定最佳 CPU 数量。</p></section>
<section id="audit"><h2>06　适用范围与复核</h2><p>只覆盖现有已校验分片。GA1 E10、GA2 E10、GA2-EC E9 均完成 16 卡分组短测，最终并发配对使用 GA2-EC。五路原图按标定裁出长焦。固定版本的私有 TorchScript 接口随软件升级需要复测。暂未实现反应式周车挖掘、仿真状态恢复、教师接管或训练。</p>
<details><summary>实际队列任务、失败原因及计时</summary>{job_table}<p>首次分组任务未把设备掩码传给子进程，同卡挤占后显存不足。修复后逐进程核对单卡可见性并记录 UUID。旧版按顺序等待进程退出，拖长了任务总时长。最终版先统一发出退出信号。期间发生过共享盘读取句柄过期，重读后按相同任务单和回执核查。</p></details>
<details open><summary>运行说明、输入、源代码与验收证据</summary><div class="evidence">{evidence}</div></details>
<p class="foot">只读复查原始回执可运行 <code>code/env code/verify.py runs/we1215-eval16-serial/eval/00-lanes1 runs/we1215-eval16-02/eval/00-lanes4</code>。汇总脚本 <code>code/env ops/accept.py</code> 只更新任务包 checks/acceptance.json。报告生成脚本只写本报告。</p>
</section></article></main></html>'''
(out/'report.html').write_text(report)
print(out/'report.html')
