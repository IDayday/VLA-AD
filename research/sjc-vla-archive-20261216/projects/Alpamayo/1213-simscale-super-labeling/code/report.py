"""Build the standalone report from accepted tables and the five notes."""
from base import *
from html import escape as esc
import base64,io,csv
from PIL import Image
out=ROOT.parent/'doc/work-output'/ROOT.name
out.mkdir(exist_ok=True,parents=True)
M=read(REC/'metrics.json')
D=read(REC/'diagnostics.json')
N=read(REC/'interpretation.json')
A,L,Bs,C,P,Q=M['A'],M['A64'],M['B'],M['C'],M['A_pair'],M['C_pair']
H=D['hint']
def ratio(n,d):
    return f'{n}/{d} · {100*n/d:.1f}%' if d else '—'
def td(x):return '<td>'+str(x)+'</td>'
def table(header,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(map(td,r))+'</tr>' for r in rows)+'</tbody></table></div>'
def hit(v,k):
    a=v[k]; return a['actions'].get(k,0)
def trend(t,v,k):
    a=v[k]; ac=a['actions']; other='down' if k=='up' else 'up'
    return [t,'加速' if k=='up' else '减速',a['n'],ratio(hit(v,k),a['n']),ac.get(other,0),ac.get('stop',0),ac.get('steady',0)+ac.get('other',0)]
def trtab(vs):
    return table(['条件','轨迹','明确趋势','同向提及','反向','停车','其余'],[trend(name,d,k) for name,d in vs if d['n'] for k in ['up','down']])
def opp(v):return v['speed_check'].get('opposite',0)
def checks(vs):
    return table(['样本','总数','方向可比','反向 / 可比','加速却说停车¹','全字段超时','核心超时'],[
        [name,v['n'],ratio(v['speed_compared'],v['n']),ratio(opp(v),v['speed_compared']),v['stop_up'],v['any_overtime'],v['chain_overtime']] for name,v in vs])
def chart(vs):
    body=''
    for name,v in vs:
        a=v['up']; n=a['n']
        good=hit(v,'up'); bad=a['actions'].get('down',0); stop=a['actions'].get('stop',0)
        sizes=[good,bad,stop,n-good-bad-stop]
        bar=''.join(f'<i style="width:{x/n*100:.3f}%;background:{color}" title="{x}/{n}"></i>' for x,color in zip(sizes,['#007b70','#c24739','#e2a24a','#d8e0e6']))
        body+=f'<div class="row"><span>{name}</span><div class="bar">{bar}</div><b>{ratio(good,n)}</b></div>'
    return '<figure><h3>轨迹明显加速时，有多少解释明确说了加速？</h3><p class="note">右侧为同向提及数和占比。悬停可查看分段计数。</p>'+body+'<div class="legend"><b>● 同向加速</b><span style="color:#c24739">● 反向减速</span><span style="color:#ae6500">● 停车</span><span>● 其他或未提及</span></div></figure>'
groups=[('真实 6.4 s',L),('真实 4 s',A),('合成分层 4 s',Bs),('成对专项 4 s',C)]
cn={'braking':'制动','curve':'弯道','recovery':'偏离恢复','ordinary':'常规','obstacle':'避障','interaction':'交互','junction':'路口'}
titles=[('intro','结论'),('nav','真实场景截短'),('sim','七类合成场景'),('pairs','反向纠偏'),('hint','提示补充实验'),('review','五条诊断案例'),('audit','口径与复核')]
def section(i):
    key,title=titles[i]
    return f'<h2 id="{key}"><small>0{i+1}</small>{title}</h2>'
def stat(v,label):
    return f'<article><strong>{v}</strong>{label}</article>'
def links(items):
    return ' '.join(f'<a class="link" href="../../../{ROOT.name}/{path}">{label}</a>' for path,label in items)
def details(title,body):
    return f'<details><summary>{title}</summary>{body}</details>'
def sens():
    names={'A64':'真实长','A':'真实短','B':'七类','C':'专项'}
    return table(['阈值 m/s','组别','趋势','数量','同向','反向','停车'],[[r['threshold'],names[r['group']],'加速' if r['trend']=='up' else '减速',r['n'],r['match'],r['opposite'],r['stop']] for r in D['sensitivity']])
def examples():
    image=Image.open(DATA/'review.jpg')
    rows=read(DATA/'review.json')
    out=''
    for i,(r,note) in enumerate(zip(rows,N['cases'],strict=True)):
        buf=io.BytesIO()
        image.crop((0,182*i,960,182*i+178)).save(buf,format='JPEG',quality=90)
        encoded=base64.b64encode(buf.getvalue()).decode()
        speeds=' → '.join(f'{v:.1f}' for v in r['speeds'][::2])
        original=f'<p>6.4 秒 · {esc(r["longer"])}</p>' if r['longer'] else ''
        out+=f"""<figure><h3>{esc(r['label'])}　<code>{r['token']}</code></h3><img loading="lazy" alt="子场景当前左前、前、右前相机" src="data:image/jpeg;base64,{encoded}">
        <p class="note">速度 {speeds} m/s　·　4 秒净航向变化 {r['yaw'][-1]:+.1f}°</p>{original}<p>4 秒 · {esc(r['text'])}</p><b>{esc(note)}</b></figure>"""
    return out
def ctable():
    return table(['样本','超过 12°¹','方向可比','与净偏转同向','疑似纠偏','纠偏写成转弯'],[[n,v['direction_known'],v['dir_compared'],v['lat_check'].get('same',0),v['correction'],v['turn_on_correction']] for n,v in groups[2:]])
t=D['time']; q=D['A']['all']
job=read(REC/'inference.json')
pilot=sum(x['n'] for x in [A,Bs,C])
v=Bs
cover=table(['项目','分层 B','专项 C'],[
    ['明确提到前车，走廊内未找到车辆',ratio(v['lead_missing'],v['lead']) if v['lead'] else '—',ratio(C['lead_missing'],C['lead'])],
    ['提红灯，当前帧没有红灯记录',ratio(v['red_missing'],v['red']),ratio(C['red_missing'],C['red'])],
    ['提及行人或骑行者',v['vru'],C['vru']],['只输出核心因果链',v['only_chain'],C['only_chain']],['不同核心句数',v['unique'],C['unique']],
])
style="""
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#193346;font:16px/1.78 -apple-system,BlinkMacSystemFont,"Microsoft Yahei",sans-serif}main{margin:0 auto;max-width:1280px;padding:30px 36px 84px 255px}nav{position:fixed;left:max(16px,calc(50% - 620px));width:194px;top:48px;font-size:14px}nav a{display:block;padding:8px;color:#466073;text-decoration:none;border-left:2px solid #d5e1e4}nav a:hover,nav a.sel{color:#007568;border-color:#007568;background:#e2efed}
nav b{display:block;padding:9px 0 17px}header{background:#102f42;color:white;padding:32px 36px;border-radius:16px;border-bottom:6px solid #28b4a1}header p{color:#d3e6eb}h1{font-size:clamp(26px,3vw,38px);line-height:1.35;margin:12px 0}small{color:#168375;letter-spacing:.12em;margin-right:14px;font-size:13px}header small{color:#83e4d6}h2{font-size:25px;margin:40px 0 10px;scroll-margin-top:16px}h3{font-size:17px;margin:4px 0}figure,.scroll,details,article{margin:16px 0;background:white;border:1px solid #dde5e9;border-radius:13px}figure,details,article{padding:18px 20px}p{margin:10px 0}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}article{font-size:14px;color:#486270}strong{display:block;font-size:25px;color:#006e65}summary{cursor:pointer;color:#126b69;font-weight:600}table{width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:14px}.scroll{overflow:auto}th,td{text-align:center;border-bottom:1px solid #ebf0f1;padding:10px 12px}th:first-child,td:first-child{text-align:left}th{background:#e1eeef;color:#254859}tr:last-child td{border:0}
.note,.legend{color:#536e7e;font-size:14px}.box{background:#e2f2ef;border-left:4px solid #008676;padding:14px 19px;margin:12px 0}img{width:100%;height:auto;border-radius:7px}code{font-size:13px;overflow-wrap:anywhere}a{color:#007066}a.link{display:inline-block;padding:4px 9px;background:#e9f4f4;border-radius:6px;margin:3px;font-size:14px}.row{display:grid;grid-template-columns:123px auto 144px;align-items:center;gap:8px;margin:10px 0;font-size:14px}.row b{text-align:right}.bar{display:flex;overflow:hidden;border-radius:5px;height:18px}.legend{display:flex;gap:20px;flex-wrap:wrap}.legend b{color:#007b70}figure b{color:#007166}
@media(max-width:900px){nav{position:static;width:auto;padding:10px 16px}nav a{display:inline-block}nav b{display:none}main{padding:12px 15px 60px}header{padding:22px}.stats{grid-template-columns:1fr}article{margin:0}.row{grid-template-columns:85px auto 100px;font-size:12px}}
@media print{nav{display:none}main{padding:0}figure,table{break-inside:avoid}body{background:white}}
"""
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SimScale 4 秒驾驶因果链标注试验</title><style>{style}</style><body>
<nav><b>Alpamayo　/　1213</b>{''.join(f'<a href="#{k}">{i+1:02d}　{label}</a>' for i,(k,label) in enumerate(titles))}</nav>
<main><header id="intro"><small>ALPAMAYO 2 SUPER　 /　 2026.12.13</small><h1>SimScale 的 4 秒轨迹能解释对吗？</h1><p>{esc(N['verdict'])}</p></header>
<div class="stats">{stat(f'{pilot:,} / 1,234','新生成有效因果链 · 包含真实对照')}{stat(f"{opp(Bs)} / {Bs['speed_compared']}",'七类中明确加减速方向相反')}{stat(str(Q['both_match'])+' / '+str(Q['n']),'两条都明确说对净偏转方向的配对')}</div>
<p>沿用发布版 Super 的官方自动标注模板，输入 4 帧历史图像、历史轨迹和未来轨迹。4 秒独立编码为 80 个动作 token。模型只看到截至当前时刻的相机画面。标签描述合成场景中 PDM 规划器给出的动作，无法直接证明其内部决策原因。</p>
{chart(groups)}
<p class="box">{esc(N['recommend'])}</p>
{section(1)}
<p>从已有的共同 TRAIN 标注中随机取 300 条。每条保持相机、历史轨迹和基础种子相同，分别用 6.4 秒原标注和 4 秒新标注对照前四秒。6.4 秒解释也可能描述后续行为。{P['n']} 条实际生成种子一致，其中 {P['same_chain']} 条核心句完全相同（忽略大小写、空白及末尾句点）。</p>
{trtab(groups[:2])}
<p>{esc(N['nav'])} 同种子且趋势明确的 {q['n']} 条中，缩短后新增 {q['gain']} 条同向提及、失去 {q['loss']} 条。按场景配对的双侧精确检验 p = {q['exact_p']:.3g}。未检出差异也不足以证明等效。</p>
{checks(groups)}
<p class="note">方向可比要求轨迹有明确趋势且核心句开头明确说加速或减速。¹ 轨迹明显加速、未来每个半秒均速均超过 0.5 m/s，文本却以停车开头。超时项为含显式秒数区间、右端超过所给时域的样本数。辅助字段与核心句可重叠。</p>
{section(2)}
<p>从最新 v2 名单按七个主类各抽 100 条，每个父场景只取一条。表内样本数按有效生成计。分层比例与原始 65K 不同，未按总体权重外推。动作冲突与速度趋势都由脚本识别，指标反映特定语句的风险，无法直接给出整句准确率。</p>
{trtab(groups[2:3])}
{table(['主类','样本','加速同向 / 加速','减速同向 / 减速','反向 / 可比','加速却说停车'],[[cn[k],s['n'],ratio(hit(s,'up'),s['up']['n']),ratio(hit(s,'down'),s['down']['n']),ratio(opp(s),s['speed_compared']),s['stop_up']] for k,s in M['strata'].items()])}
<p>{esc(N['sim'])}</p>
{details('查看前车、红灯及行人等证据筛查',cover+'<p>当前帧以前方 0–60 米、横向左右各 5 米作为车辆候选范围。红灯仅查当前灯态记录，不能判断是否控制本车。对象盒缺失、遮挡及道路弯曲会导致漏检。行人和骑行者缺乏完整对象真值。以上均是复核线索。</p>')}
{section(3)}
<p>同父场景配对中，两条合成轨迹的净航向变化分别超过 +12° 和低于 −12°。共 {Q['n']} 对，两边都没在开头说明横向方向的有 {Q['sides'].get('0',0)} 对，仅一边说明的有 {Q['sides'].get('1',0)} 对，两边都说明的有 {Q['sides'].get('2',0)} 对。{Q['same']} 对核心句完全相同。方向未提及时，解释可能聚焦纵向速度。</p>
{ctable()}
<p class="note">¹ 严格大于 12°。转向词和净航向变化只是初筛，避让后回正、弯道和换道可能出现不同方向。疑似纠偏由直行指令、路线变化、相对道路航向误差共同判断。</p><p>{esc(N['pairs'])}</p>
{section(4)}
<p>追加单卡小样本，按轨迹选取 12 条加速、12 条减速、4 对直行回正。加入明确的 4 秒时域、速度序列、路线相对误差及动作表达要求，其余配置保持不变。已尝试 {H['attempts']}/32 条，得到 {H['successful']} 条有效标注，同种子可比较 {H['paired']} 条，核心句完全相同 {H['same']} 条。</p>
{trtab([('默认提示',H['baseline']['B']),('补充提示',H['hint']['B'])])}
<p>{esc(N['hint'])} 该项为探索性诊断，速度信息和表达指令一起改变，无法把效果归因于其中一项，也不能据此背书因果事实。</p>
{section(5)}
<p>脚本按预设条件和哈希选定以下五条。视图从左到右为当前左前、正前、右前，速度按 0、1、2、3、4 秒附近的半秒段估计。只用于理解风险，未做大规模人工打分。</p>
{details('展开五条图文及轨迹证据',examples())}
{section(6)}
<p>16 卡单节点，每卡一个 Super 实例、CPU 单条预取。DSW 原 6.4 秒重放与归档一致，4 条短输入冒烟通过。16 卡参考重放全部一致。含加载和参考重放耗时 {t['wall_seconds']/60:.1f} 分钟，每秒处理 {t['throughput']:.2f} 条。卡上单条生成耗时中位数 {t['median']:.2f} 秒，P90 为 {t['p90']:.2f} 秒，峰值显存 {t['peak']:.1f} GiB。主试验缺失 {M['missing']} 条，失败 {M['errors']} 条。{esc(N["coverage"])}</p>
{details('动作定义、覆盖边界与敏感性','''<p>首末一秒均速差至少 1.5 m/s，从起点到逐秒均速无超过 0.3 m/s 的反向变化。核心句开头明确提及加速或减速才比较方向。停车、稳速和其他表达单列。敏感性表中将该门槛改成 1 或 2 m/s。双侧精确检验只考虑有无明确同向提及的配对变动。三组父场景互斥，采集日志有重叠，C 内按父场景成对。检验未校正同日志相关性。</p><p>直行、路线变化小于 6°、初始航向误差至少 6°、绝对误差缩小超过 3° 的样本标为疑似纠偏。分析只筛查因果链开头的常见英文动作，可能漏掉复合句、隐含语义、特殊词序及句子后半的动作。辅助时间范围用正则筛查，不能核实所有单点时间。合成轨迹从 2 Hz 插值，不会新增测量信息。</p>'''+sens())}
{details('复核与文件索引','<p>原始数据保留在工作区。正文图表可离线阅读，下列文件需在工作区内打开。按计划中的复核顺序运行。运行分析脚本会更新当前任务包的分析表。</p>'+links([('PLAN.md','任务与复核'),('code/freeze.py','抽样'),('code/label4.py','标注'),('code/evidence.py','轨迹与对象'),('code/analyze.py','自动筛查'),('code/hint.py','提示试验'),('code/diagnostics.py','配对统计'),('code/review.py','小样本选择'),('code/accept.py','验收脚本'),('code/report.py','报告生成'),('data/roster.json','主清单'),('data/a64.json','长对照'),('data/labels4.jsonl','短标注'),('data/motion.json','轨迹证据'),('data/screen.csv','逐条筛查'),('data/errors.json','失败例外'),('data/sensitivity.csv','阈值敏感性'),('data/hint.json','补充输入'),('data/pairs.csv','配对结果'),('data/hint-output.json','补充标注'),('data/review.json','图像来源'),('records/freeze.json','输入指纹'),('records/smoke.json','冒烟'),('records/inference.json','16 卡'),('records/metrics.json','主指标'),('records/diagnostics.json','诊断'),('records/accepted.json','交付验收')]))}
</main><script>const links=[...document.querySelectorAll("nav a")];function mark(){{let active=links.filter(a=>document.querySelector(a.hash).getBoundingClientRect().top<110).pop()||links[0];for(let a of links)a.classList.toggle("sel",a===active)}}window.addEventListener("scroll",mark,{{passive:true}});mark()</script></body></html>"""
(out/'report.html').write_text(html)
