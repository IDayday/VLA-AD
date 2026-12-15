"""Append one coherent control section; preserve all existing report content."""
from pathlib import Path
import datetime, hashlib, html, json, os, re, shutil, uuid
from html.parser import HTMLParser

ROOT=Path(__file__).resolve().parents[1]
W=ROOT.parent.parent
REPORT=W/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'

def read(p):
    return json.loads(Path(p).read_text())

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(path,value):
    assert not path.exists()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')

class Check(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids=[]; self.links=[]; self.words=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:self.ids.append(attrs['id'])
        if tag=='a' and attrs.get('href','').startswith('#'):self.links.append(attrs['href'][1:])
    def handle_data(self,data):
        self.words.append(data)

def main():
    result=read(ROOT/'analysis/RESULTS_V1.json')
    audit=read(ROOT/'acceptance/SCIENCE_V1.json')
    assert audit['status']=='PASS_THREE_RANDOM_POLICIES_INDEPENDENT_FULL_COHORT_AUDIT'
    assert audit['primary_seed']==result['primary_seed']
    seed=result['primary_seed']; costs=audit['original_cost']
    references={p['population']:p for p in audit['main_Base_full_replay']['rows']}
    primary={r['population']:r for r in result['primary_rows']}
    def f(x):return f'{x:.4f}'
    rows=''
    for name,field,css in [('原始 IL Base','Base_ePDMS',''),('主方法：学习选择','main_ePDMS','main'),(f'随机选择：三种子中TEST最差（{seed}）','ePDMS','')]:
        values=[primary[p][field] for p in ['TRAIN','TUNE','TEST']]
        rows+=f'<tr class="{css}"><td class="left">{name}</td>'+''.join(f'<td>{f(v)}</td>' for v in values)+f'<td>{values[-1]-primary["TEST"]["Base_ePDMS"]:+.4f}</td></tr>'
    allrows=''
    for s in [20261026,20261027,20261028]:
        d={r['population']:r for r in result['rows'] if r['seed']==s}
        allrows+=f'<tr><td>{s}{"（主行）" if s==seed else ""}</td>'+''.join(f'<td>{f(d[p]["ePDMS"])}</td>' for p in ['TRAIN','TUNE','TEST'])+f'<td>{d["TEST"]["delta_Base"]:+.4f}</td><td>{d["TEST"]["delta_main"]:+.4f}</td></tr>'
    meanrow='<tr><td>三种子均值 ± 标准差</td>'+''.join(f'<td>{d["mean"]:.4f} ± {d["sample_std"]:.4f}</td>' for d in result['summaries'])+'<td colspan="2">随机选择种子波动，不是训练波动</td></tr>'
    test=primary['TEST']; ci=next(r for r in audit['confidence'] if r['seed']==seed)
    mean_test=next(r for r in result['summaries'] if r['population']=='TEST')['mean']
    paths=[ROOT/'manifests/FROZEN_PROTOCOL_V1.json',ROOT/'analysis/RESULTS_V1.json',ROOT/'acceptance/SCIENCE_V1.json',ROOT/'analysis/COST_V1.json']
    section=f'''<section id="random-selection"><h2>同一个修复库，随机选择是否也能获得收益？</h2>
<p>固定正式IL／v2主方法的D48／K32／λ1修复库及原生动作头，只把学习选择改为在Base＋32专家中均匀随机选一个。每个场景选定一次，沿用于S0—S4。该实验检验选择本身的作用，不改变专家的质量或数量。</p>
<div class="note">三个预先声明的随机种子，TEST分别为84.1933、84.1635、84.2936。按用户指定，主汇报取最差的{seed}：<b>{test['ePDMS']:.4f} ePDMS</b>，较Base {test['delta_Base']:+.4f}，较主方法 {test['delta_main']:+.4f}。三种子均值为{mean_test:.4f}。拥有有效专家库，并不意味着任意使用专家就能获益；学习选择在这套库上兑现了明显收益。</div>
<div class="scroll"><table><thead><tr><th class="left">固定候选库，只改变选择</th><th>TRAIN<br>85,813例</th><th>TUNE<br>17,475例</th><th>TEST<br>12,146例</th><th>TEST相对Base</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="muted">全部为五动作噪声的普通ePDMS，最终执行原生动作头。主方法是本批冻结的20261027／E4历史最高观察，非新的独立确认；随机主行是三个选择种子中的最差TEST，而非随机策略的期望成绩。TRAIN／TUNE沿用同一个随机种子，没有分别挑各集合最低值。</p>
<details><summary>全部三个随机种子、均值与波动</summary><div class="scroll"><table><thead><tr><th>选择seed</th><th>TRAIN</th><th>TUNE</th><th>TEST</th><th>TEST相对Base</th><th>TEST相对主方法</th></tr></thead><tbody>{allrows}{meanrow}</tbody></table></div>
<p>未更换或追加随机种子。Base以1／33的概率参加随机抽取；{seed}在TEST实际选择Base的比例为{test['Base_choice_fraction']*100:.3f}%。随机策略无需图像或评分信息决定候选；动作头仍读取原始场景条件及选中的修复表征。</p>
<p>给定主行这一固定策略，按{ci['sessions']}个采集会话进行10,000次配对自助法：相对Base的描述性95%区间为[{ci['delta_Base_95CI'][0]:+.4f}, {ci['delta_Base_95CI'][1]:+.4f}]，相对主方法为[{ci['delta_main_95CI'][0]:+.4f}, {ci['delta_main_95CI'][1]:+.4f}]。区间未校正按TEST取最差种子的选择，也不能代替训练种子稳定性证据。</p></details>
<details><summary>为何能够复用轨迹，以及v2混合策略如何正确评价</summary><p>33候选×五噪声原生轨迹与真实反馈已完整保存。随机选择仅索引这些已执行的原生候选，因此不必重新生成相同轨迹。每个场景和其前驱可能选不同专家；评价使用各自实际选中候选的EC边，不平均“某个专家应用于全部场景”的单独成绩。先做DSW CPU小面板，与已验收精确实现最大误差0；随后在完整三集合重放主方法与Base，逐例误差均小于1e−8。另一个审计脚本从冻结随机抽样重新推导九组完整结果并核查全部115,434行、会话隔离、候选频率及真实混合策略EC。</p><p>此对照可以支持“有选择地使用修复比随机使用更好”，不能单独证明某种路由架构、评分器预训练或某个特定模块独有的贡献，也不涉及新的Oracle搜索。</p></details>
<details><summary>新增计算成本及复核入口</summary><p>正式评价作为公共队列最高优先级纯CPU任务，与在途GPU长训并行。此次查表及精确聚合耗时{costs['wall_seconds']:.2f}秒，实测进程CPU {costs['measured_process_CPU_seconds']:.2f}秒，申请4核／8GiB，峰值RSS约{costs['peak_RSS_KiB']/1024**2:.2f}GiB，新增GPU推理0卡时；独立审计另用{audit['audit_wall_seconds']:.2f}秒墙钟。原库的轨迹构建及完整反馈属于复用历史资产，不将其原始成本记为0。本次离线查表不构成原图部署时延测量。</p>'''+''.join(f'<p><code>{html.escape(str(p))}</code></p>' for p in paths)+'''</details></section>'''
    assert all(f'{r["ePDMS"]:.4f}' in section for r in result['rows'])
    old=REPORT.read_text(); before=digest(REPORT)
    assert 'id="random-selection"' not in old
    token=re.search(r'<section\b[^>]*\bid=["\']half-strength["\'][^>]*>',old)
    assert token
    new=old[:token.start()]+section+old[token.start():]
    nav='<a href="#random-selection">同库随机选择对照</a>'
    anchor='<a href="#half-strength">'
    assert new.count(anchor)==1
    new=new.replace(anchor,nav+anchor,1)
    assert new.replace(section,'',1).replace(nav,'',1)==old
    parser=Check();parser.feed(new)
    assert len(set(parser.ids))==len(parser.ids)
    assert set(parser.links)<=set(parser.ids)
    text=' '.join(parser.words)
    for row in result['rows']:assert f'{row["ePDMS"]:.4f}' in text
    folder=ROOT/'report_delivery';folder.mkdir(exist_ok=False)
    backup=folder/'PREVIOUS_REPORT.html';shutil.copy2(REPORT,backup)
    assert digest(backup)==before
    staged=folder/'STAGED_REPORT.html';staged.write_text(new)
    assert digest(REPORT)==before, 'Concurrent report changed; do not overwrite'
    temp=REPORT.with_name(REPORT.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(new);os.replace(temp,REPORT)
    assert REPORT.read_text()==new
    save(ROOT/'acceptance/COMPLETE_V1.json',dict(status='PASS_RANDOM_SELECTION_THREE_SEEDS_COMPLETE_AND_REPORTED',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), primary_seed=seed,
        primary_TEST_ePDMS=test['ePDMS'], all_three_TEST=[r['ePDMS'] for r in result['rows'] if r['population']=='TEST'],
        independent_science=str(ROOT/'acceptance/SCIENCE_V1.json'), report=str(REPORT), report_sha256=digest(REPORT),
        previous_report=str(backup), previous_report_sha256=before, previous_content_preserved=True,
        numeric_HTML_ids_anchors_checked=True, selected_worst_declared_transparently=True,
        no_new_GPU_inference=True, no_inflight_training_stopped=True))
    print('RANDOM_SELECTION_REPORTED_AND_ACCEPTED',seed,f(test['ePDMS']),flush=True)

if __name__=='__main__':main()
