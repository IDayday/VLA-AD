"""Build a standalone advisor briefing from the captured, immutable evidence."""
from pathlib import Path
import base64
import csv
import hashlib
import html
import json
import re
import argparse
from datetime import datetime, timezone, timedelta
from bs4 import BeautifulSoup

ROOT = Path('/mnt/workspace/ReCogDrive')
TASK = ROOT / '1027-representation_research_briefing'
OUT = ROOT / 'doc/work-output/1027-representation_research_briefing'
FINAL = TASK / 'sources/phase3_final_v1'


def read(name):
    path = FINAL / name
    if name != 'MANIFEST.json' and path.exists():
        return json.loads(path.read_text())
    return json.loads((TASK / 'sources' / name).read_text())


def table(headers, rows, left=(0,), classes=''):
    def row(values, tag):
        return '<tr>' + ''.join(f'<{tag} class="{"left" if i in left else "center"}">{v}</{tag}>' for i, v in enumerate(values)) + '</tr>'
    return f'<div class="table-wrap"><table class="{classes}"><thead>{row(headers, "th")}</thead><tbody>' + ''.join(row(r, 'td') for r in rows) + '</tbody></table></div>'


def gain(x):
    return f'<span class="{"positive" if x >= 0 else "negative"}">{x:+.4f}</span>'


def figure(name, caption, alt=None):
    p = TASK / 'assets' / name
    mime = 'image/svg+xml' if p.suffix == '.svg' else 'image/png'
    src = 'data:' + mime + ';base64,' + base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="{src}" alt="{html.escape(alt or caption, quote=True)}" loading="lazy"><figcaption>{caption}</figcaption></figure>'


FONT = '"Noto Sans CJK SC","Microsoft YaHei",sans-serif'


def svg_start(w, h, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><title>{title}</title>',
            f'<style>text{{font-family:{FONT};fill:#20394b}}.small{{fill:#617685}}</style>',
            f'<rect width="{w}" height="{h}" fill="#fff"/>',
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#688797"/></marker></defs>']


def text(parts, x, y, value, size=20, weight=400, anchor='start', color='#20394b'):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" style="fill:{color}">{html.escape(value)}</text>')


def box(parts, x, y, w, h, title, lines=(), color='#167d80', fill='#f1f8f7', title_size=21):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{color}" stroke-width="1.5"/>')
    text(parts, x + w / 2, y + 32, title, title_size, 650, 'middle', color)
    for i, line in enumerate(lines):
        text(parts, x + w / 2, y + 62 + 25 * i, line, 17, 400, 'middle', '#526b7b')


def arrow(parts, points, dashed=False):
    parts.append(f'<polyline points="{points}" fill="none" stroke="#688797" stroke-width="2" marker-end="url(#arrow)"' + (' stroke-dasharray="6 5"' if dashed else '') + '/>')


def diagrams():
    s = svg_start(1200, 700, '共同专家库，推理时干预与参数化蒸馏两条路线')
    text(s, 32, 41, '共同前置：用同场景反事实，构建少量有效修复专家', 26, 700)
    box(s, 30, 70, 240, 115, '同一场景，两种状态', ['Base失败 ↔ GT辅助优化', '高质量端须实际重评分'])
    box(s, 330, 70, 240, 115, '分析可用的修复空间', ['投影后384维 → D48/R48', '比较配对差分与残差结构'])
    box(s, 630, 70, 240, 115, '拟合与冻结少量专家', ['方向分组＋组内修复算子', '保留零干预 Base'])
    box(s, 930, 70, 240, 115, '真实行为验证', ['原力度／增强力度', '事后选择衡量库的上限'])
    for a, b in [(270, 330), (570, 630), (870, 930)]: arrow(s, f'{a},127 {b-8},127')
    arrow(s, '1050,185 1050,220 306,220 306,257')
    arrow(s, '1050,220 894,220 894,257')
    s.append('<rect x="30" y="265" width="550" height="380" rx="15" fill="#eef5fc" stroke="#c3d5e6"/>')
    s.append('<rect x="620" y="265" width="550" height="380" rx="15" fill="#f0f7f3" stroke="#c6ddd0"/>')
    text(s, 56, 306, '路线 A｜推理时干预：本报告重心', 25, 700, color='#2f6298')
    box(s, 65, 337, 480, 105, '场景 → ROUTE → 选择 Base 或某个专家', ['训练专门的收益／偏好读出；普通输入作决策'], '#32679e', '#fff')
    arrow(s, '305,442 305,469')
    box(s, 65, 480, 480, 105, '冻结驾驶分支，执行获选修复并生成轨迹', ['部署保留路由与专家；不依赖真实PDMS'], '#32679e', '#fff')
    text(s, 305, 620, '要解决：看到场景后，选得准不准？', 20, 650, 'middle', '#32679e')
    text(s, 646, 306, '路线 B｜参数化蒸馏：合作方向', 25, 700, color='#23785c')
    box(s, 655, 337, 480, 105, '离线选定优质执行 → 保存轨迹与内部状态', ['将专家执行变成一致、可学习的训练目标'], '#287d61', '#fff')
    arrow(s, '895,442 895,469')
    box(s, 655, 480, 480, 105, '更新学生驾驶参数，吸收修复能力', ['部署期由学生自己产生行为；无需显式选专家'], '#287d61', '#fff')
    text(s, 895, 620, '要解决：能力能否学进同一套驾驶参数？', 20, 650, 'middle', '#23785c')
    text(s, 600, 683, '两条路线共享有效专家；评价分别看普通路由收益与学生模型收益，均不能由事后上限替代。', 18, 400, 'middle', '#617685')
    s.append('</svg>'); (TASK / 'assets/two_routes_workflow.svg').write_text(''.join(s))
    s = svg_start(1200, 520, '冻结驾驶前缀，末尾ROUTE查询读取场景并选择修复专家')
    text(s, 30, 40, '让驾驶表征继续负责驾驶，让辅助查询专门判断修复收益', 25, 700)
    box(s, 30, 80, 255, 100, '原始多模态输入', ['图像／导航／历史等'], '#627f91', '#f5f8fa')
    box(s, 335, 80, 255, 100, '原 VLM 驾驶分支 · 冻结', ['视觉编码器＋28层语言骨干'], '#627f91', '#f5f8fa', 20)
    box(s, 640, 80, 235, 100, '原接口表征 · 384维', ['原投影与Token布局保留'], '#627f91', '#f5f8fa', 20)
    box(s, 925, 80, 245, 100, 'Base／八专家修复', ['仅修改获选分支的内部状态'], '#167d80', '#eef8f6', 20)
    arrow(s, '285,130 327,130'); arrow(s, '590,130 632,130'); arrow(s, '875,130 917,130')
    box(s, 335, 270, 255, 110, '末尾 ROUTE 查询', ['从第一层参与辅助计算', '读取原场景前缀的逐层K/V'], '#32679e', '#edf5fd')
    box(s, 640, 270, 235, 110, '1536维读出＋状态', ['收益回归／分差加权排序', 'Base相对收益恒为0'], '#32679e', '#edf5fd', 20)
    box(s, 925, 270, 245, 110, '选择器', ['每场景固定一个选项', 'S0–S4沿用该选项'], '#32679e', '#edf5fd')
    arrow(s, '462,180 462,260', True); arrow(s, '590,325 632,325'); arrow(s, '875,325 917,325'); arrow(s, '1047,270 1047,190', True)
    box(s, 30, 270, 255, 110, '辅助路径可训练', ['ROUTE／头／辅助LoRA', '或辅助记忆变换'], '#b37a32', '#fff8ee', 20)
    arrow(s, '285,325 327,325', True)
    text(s, 600, 438, '获选接口 → 冻结动作头去噪 → 轨迹；ROUTE不进入原驾驶汇聚或动作头条件。', 20, 650, 'middle')
    text(s, 600, 480, '候选轨迹辅助变体会额外生成计划供判断；它与只运行一次动作头的前置路由分开报告。', 18, 400, 'middle', '#617685')
    s.append('</svg>'); (TASK / 'assets/route_architecture.svg').write_text(''.join(s))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--revise-draft',action='store_true',help='User-authorized revision; prior draft must be backed up')
    args=parser.parse_args()
    target=OUT / 'representation_repair_briefing.html'
    if target.exists():
        assert args.revise_draft, 'Use --revise-draft for an authorized revision'
        previous=json.loads((TASK/'analysis/VALIDATION.json').read_text())
        assert hashlib.sha256(target.read_bytes()).hexdigest()==previous['sha256'],'Draft changed outside the audited version'
        backups=list((TASK/'revisions').glob('*/representation_repair_briefing.html'))
        assert any(p.read_bytes()==target.read_bytes() for p in backups),'Back up the current draft before revision'
    original_manifest = read('MANIFEST.json')
    final_manifest = json.loads((FINAL / 'MANIFEST.json').read_text())
    manifest = dict(final_manifest)
    manifest['sources'] = original_manifest['sources'] + final_manifest['sources']
    for item in manifest['sources']:
        assert hashlib.sha256(Path(item['snapshot']).read_bytes()).hexdigest() == item['sha256']
    diagrams()
    phase2 = read('phase2_results.json')
    p3 = read('phase3_results.json')
    best = p3['best_observed']
    rows3 = p3['results']
    def r3(route, step=4023, view='RAW0'):
        return next(r for r in rows3 if r['route'] == route and r['step'] == step and r['view'] == view)
    core = [('A00', '普通 ROUTE'), ('A10', 'ROUTE＋中部辅助LoRA'), ('A20', 'ROUTE＋非线性V记忆变换')]
    core_rows = []
    for no, title in core:
        yes = no[:-1] + '1'
        a, b = r3(no), r3(yes)
        core_rows.append([title, gain(a['gain']), gain(b['gain']), gain(b['gain'] - a['gain'])])
    seed = next(x for x in read('phase3_seed_review.json')['comparisons'] if x['setting'] == 'COMMON_FINAL_EPOCH3' and x['view'] == 'RAW0')
    seedrows = [[str(x['seed']), gain(x['no_candidate_TEST_gain']), gain(x['candidate_TEST_gain']), gain(x['candidate_minus_no_candidate_TEST'])] for x in seed['rows']]
    bounds = read('best_decision_diagnostic.json')['results']
    diagrows = []
    for key, name, rule in [('actual', '实际普通路由', '由可见输入自行决定启停与专家'),
                            ('perfect_enable_only', '只完美纠正是否启用', '保留模型首选非Base专家；按真实分数决定启用或回退'),
                            ('perfect_expert_only', '只完美纠正选哪个', '保留原启用场景；启用后必须在八个专家中选最优'),
                            ('perfect_enable_and_expert', '启用与专家都完美', 'Base＋八专家的场景固定事后上限')]:
        r = bounds[key]
        diagrows.append([name, rule, f'{r["PDMS"]:.4f}', gain(r['increment_vs_actual'])])
    inter = [x for x in p3['paired_contrasts'] if x['contrast'] in ('LoRA_x_candidate', 'Memory_x_candidate') and x.get('step') == 4023 and x['view'] == 'RAW0']
    interrows = [[x['contrast'].replace('LoRA_x_candidate', 'LoRA × 候选').replace('Memory_x_candidate', 'Memory × 候选'), gain(x['PDMS_difference']), f'[{x["session_95pct_interval"][0]:+.4f}, {x["session_95pct_interval"][1]:+.4f}]', f'{x["Holm_p"]:.3f}'] for x in inter]
    teachers = BeautifulSoup((TASK / 'sources/interface_repair.html').read_text(), 'html.parser')
    six = next(t for t in teachers.find_all('table') if '96.8531' in t.get_text() and '完整训练PDMS' in t.get_text())
    sixrows = [[html.escape(c.get_text(' ', strip=True)) for c in tr.find_all(['th', 'td'])] for tr in six.find_all('tr')][1:]
    assert len(sixrows) == 7
    p1 = BeautifulSoup((TASK / 'sources/route_token.html').read_text(), 'html.parser')
    t = next(t for t in p1.find_all('table') if '原力度／收益回归' in t.get_text() and 'TEST' in t.get_text())
    p1rows = [[html.escape(c.get_text(' ', strip=True)) for c in tr.find_all(['th', 'td'])] for tr in t.find_all('tr')][1:]
    assert len(p1rows) == 4
    common_epoch_rows = []
    names = [ ('B_MEM_P0_Q2','Memory＋2 ROUTE'), ('B_MEM_P0_Q4','Memory＋4 ROUTE'),
              ('B_MEM_P1_Q2','Memory＋候选＋2 ROUTE'), ('B_MEM_P1_Q4','Memory＋候选＋4 ROUTE'),
              ('J_ML_P0','Memory＋中部LoRA'), ('J_ML_P1','Memory＋中部LoRA＋候选'),
              ('D_A10_BASE384','中部LoRA＋Base384'), ('D_A11_BASE384','中部LoRA＋Base384＋候选'),
              ('D_A10_LATE8','后部LoRA'), ('D_A11_LATE8','后部LoRA＋候选')]
    for name, label in names:
        r = r3(name)
        common_epoch_rows.append([label, f'{r["PDMS"]:.4f}', gain(r['gain'])])
    headrows = [[label, gain(r3(name)['gain'])] for name,label in [('C1_SHARED','共享候选MLP'),('C2_SELF','候选集合自注意力'),('C3_CROSS_V','候选→场景V交叉注意力'),('C4_MLP_MATCH_SELF','与自注意力等参MLP'),('C5_MLP_MATCH_CROSS','与交叉注意力等参MLP'),('C6_CROSS_K','候选→场景K交叉注意力')]]
    primary = [[r['route'], str(r['step']), r['view'], f'{r["PDMS"]:.4f}', gain(r['gain'])] for r in rows3 if r['route_primary']]
    phase2key = []
    representative_labels={'MEMORY_V_MLP_R16':'非线性内容记忆整理（Memory）',
                           'ADAPT8_R8':'后部八层的辅助LoRA读取',
                           'TEXT_LEARNED':'用语义文字初始化的可学习查询',
                           'ADAPT_EARLY8_R8':'前部八层的辅助LoRA读取'}
    for name in ['MEMORY_V_MLP_R16', 'ADAPT8_R8', 'TEXT_LEARNED', 'ADAPT_EARLY8_R8']:
        r = next(r for r in phase2['results'] if r['experiment'] == name and r['step'] == 4023 and r['view'] == 'raw0')
        phase2key.append([representative_labels[name], f'{r["TEST_PDMS"]:.4f}', gain(r['gain'])])
    crossed = read('phase3_crossed_components.json')
    crossrows = [[html.escape(r['name'].replace('_TEST','')), f'{r["PDMS"]:.4f}', gain(r['change_vs_original_enable_parent'])] for r in crossed['results'] if r['population'] == 'TEST']
    train = read('phase3_train_results.json')
    common_final = read('phase3_common_final_fit.json')
    expert_study = read('phase3_expert_study.json')
    joint_evidence = read('phase3_joint_evidence.json')
    training = json.loads((FINAL / 'TRAINING_SNAPSHOT.json').read_text())
    (TASK / 'analysis/TRAINING_SNAPSHOT.json').write_text(json.dumps(training, ensure_ascii=False, indent=2))
    fulltoken_rows = []
    for name, label, mechanism in [
        ('E_FULL_LINEAR', '完整Token＋线性读取', '保留各Token，线性加工后供候选查询'),
        ('E_MEAN_LINEAR', '有效Token均值＋线性读取', '先汇成一份场景摘要，控制是否保留逐Token信息'),
        ('E_FULL_MLP', '完整Token＋残差MLP', '逐Token做非线性整理，再供候选查询'),
        ('E_FULL_TRANSFORMER', '完整Token＋残差Transformer', '增加一层Token间交流，再供候选查询')]:
        r = r3(name)
        fulltoken_rows.append([label, mechanism, f'{r["PDMS"]:.4f}', gain(r['gain'])])
    fit_rows = []
    for item in common_final['rows']:
        name = item['name']
        label = {'A20':'非线性Memory · 最高观察权重', 'A11':'中部LoRA＋候选 · 共同末轮'}[name]
        assert abs(item['TEST_gain'] - r3(name)['gain']) < 1e-12
        fit_rows.append([label, gain(item['TRAIN_gain']), gain(item['TUNE_gain']), gain(item['TEST_gain'])])
    late_train = next(r for r in train['results'] if r['route']=='D_A11_LATE8' and r['route_primary'] and r['view']=='RAW0')
    late_test = r3('D_A11_LATE8')
    final_tune = read('late8_final_tune.json')
    late_tune_gain = final_tune['gain']
    fit_rows.append(['后部LoRA＋候选 · TUNE主权重／末轮', gain(late_train['gain']), gain(late_tune_gain), gain(late_test['gain'])])
    group_rows = []
    for key, label in [('failure','Base失败组'),('middle','Base中间组'),('high','Base高分组')]:
        a,b = late_train['groups'][key],late_test['groups'][key]
        group_rows.append([label,str(a['scenes']),gain(a['mean_gain']),str(b['scenes']),gain(b['mean_gain'])])
    study_names = [('W_CONTROL_FULL','匹配恢复：原加权排序'),('W_EXPERT_PAIRS','只学专家两两比较'),
                   ('W_PAIRS_ENABLED','仅在原启用区学专家比较'),('W_UTILITY_T003','直接收益 · 温度0.03'),
                   ('W_EXPERT_UTILITY','直接收益 · 温度0.1'),('W_UTILITY_T03','直接收益 · 温度0.3')]
    study_rows=[]
    for name,label in study_names:
        values={p:next(r for r in expert_study['results'] if r['name']==name and r['population']==p and r['view']=='RAW0') for p in ['TRAIN','TUNE','TEST']}
        study_rows.append([label,gain(values['TRAIN']['gain']),gain(values['TUNE']['gain']),gain(values['TEST']['gain'])])
    permutation_rows=[]
    for condition,label in [('original','原始正确配对'),('shuffle_driver384','打乱驾驶384摘要'),('shuffle_plans','打乱九候选计划'),('shuffle_both','两者同时打乱')]:
        r=next(r for r in joint_evidence['rows'] if r['population']=='TEST' and r['view']=='RAW0' and r['condition']==condition and r['decision_rule']=='ordinary_enable_and_expert')
        permutation_rows.append([label,gain(r['gain']),gain(r['change_vs_original'])])
    wave_status = []
    for wave, label in [('CORE_A_V1','读取方式 × 候选信息'),('JOINT_BJ_V1','Token数量／Memory＋LoRA联合'),('HEAD_C_V1','评分结构与等参数量控制'),('REPEAT_LOSS_V1','独立训练种子与收益回归'),('JOINT_READ_D_V1','驾驶表征旁路／后部LoRA联合'),('RICH_SCENE_E_V1','完整驾驶Token与辅助编码')]:
        rr = [x for x in training if x['wave']==wave]
        wave_status.append([label, str(len(rr)), str(sum(r['training_complete'] for r in rr)), '已纳入完整TEST' if all(r['training_complete'] for r in rr) else '进行中；尚无本稿完整TEST结论'])
    source_rows = []
    aliases = [('old_synthesis.html','原导师汇报版／复用示意图'),('interface_repair.html','新专家库、配对与散点图'),('diagnosis.html','第五批诊断与转向依据'),('route_token.html','ROUTE三阶段完成版报告'),('distillation_batch4.html','两版历史蒸馏已完成结果'),('phase3_results.json','第三阶段198个完整TEST视图'),('phase3_train_results.json','32路线主权重的64个完整TRAIN视图'),('phase3_common_final_fit.json','A20／A11共同末轮的额外完整TRAIN'),('phase3_seed_review.json','三训练种子配对复验'),('best_decision_diagnostic.json','最强已测路由的两项特权纠正'),('phase3_crossed_components.json','实际启用／专家模块交叉组合'),('phase3_expert_study.json','六组固定启用的短程专家比较'),('phase3_joint_evidence.json','完整三人群侧输入置换诊断'),('phase3_final_interpretation.json','第三阶段最终证据解释与边界'),('phase3_closeout.json','第三阶段及补充实验完成凭据')]
    by_name = {r['name']:r for r in manifest['sources']}
    for name, label in aliases:
        r = by_name[name]
        source_rows.append([label, f'<code>{html.escape(str(Path(r["source"]).relative_to(ROOT)))}</code>', f'<code>{r["sha256"][:16]}…</code>'])
    utc = datetime.fromisoformat(manifest['captured_at'])
    bj = utc.astimezone(timezone(timedelta(hours=8)))
    metadata = dict(captured_at=manifest['captured_at'], test_audit_time=p3['time'],
                    phase2_candidates=phase2['completed_models'], phase3_completed_TEST_views=p3['completed_views'],
                    phase3_training_complete=sum(r['training_complete'] for r in training),
                    phase3_training_declared=len(training), best_PDMS=best['PDMS'], best_gain=best['gain'],
                    phase3_primary_TRAIN_views=train['completed_views'],
                    phase3_short_epoch_runs=6,phase3_short_population_views=len(expert_study['results']),
                    phase3_joint_evidence_views=len(joint_evidence['rows']),
                    phase3_extra_common_final_TRAIN_weights=len(common_final['rows']),
                    completed_evidence_time=final_manifest['completion_evidence_time'],
                    remaining_to_92=92-best['PDMS'], best_diagnostic=bounds,
                    paired_three_seed_candidate_gain=seed['paired_difference_mean'],
                    research_scope='synthesis_only_no_experiments_no_monitoring',
                    sources=['sources/MANIFEST.json','sources/phase3_final_v1/MANIFEST.json'])
    dimension=json.loads((TASK/'analysis/MEDIUM_DIMENSION_RETENTION.json').read_text())
    metadata['medium_dimension_retention_source']='analysis/MEDIUM_DIMENSION_RETENTION.json'
    metadata['revision']='v4_phase3_completed_results_and_diagnosis'
    (TASK / 'analysis/REPORT_DATA.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    with (TASK / 'analysis/phase3_completed_test.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['route','step','view','PDMS','delta_PDMS','TUNE_primary'])
        for r in rows3:writer.writerow([r['route'],r['step'],r['view'],r['PDMS'],r['gain'],r['route_primary']])
    substitutions = dict(
        captured_bj=bj.strftime('%Y-%m-%d %H:%M'), captured_utc=utc.strftime('%Y-%m-%d %H:%M UTC'),
        phase3_audit_time=p3['time'], phase3_views=str(p3['completed_views']),
        phase3_done=str(metadata['phase3_training_complete']), phase3_total=str(len(training)),
        best_score=f'{best["PDMS"]:.4f}', best_gain=f'{best["gain"]:+.4f}',
        gap=f'{92-best["PDMS"]:.4f}', oracle_fraction=f'{100*best["gain"]/best["oracle_gain"]:.2f}%',
        workflow=figure('two_routes_workflow.svg','图1｜当前研究框架。专家库是共同基础：推理式路线保留外挂选择与运行时干预；参数化路线更新学生驾驶参数。两条路线的部署收益均须独立实测。'),
        route_diagram=figure('route_architecture.svg','图5｜ROUTE的读取与驾驶路径隔离。辅助路径可训练，原驾驶权重和函数保持冻结；只读取候选轨迹的变体需要额外动作头生成，不能与纯前置路由混称。'),
        scatter=figure('paired_D48_R48_scatter.png','图4｜复用第五批实测散点图：左为配对差分D48，右为残差R48。每图1807对：红色为Base失败状态，蓝色为同场景GT优化后、实际输出S0&gt;90的状态。共同PCA前两轴分别只解释18.70%／17.89%的方差；大量重叠不能证明完整空间不可判别，也不能否定干预可控性。'),
        subspace_figure=figure('subspace_intervention.svg','图2｜复用原综合报告的子空间干预示意：修改选定方向中的坐标，再合回原状态。这是概念图，图中点云不是实验数据。'),
        dimension_retention_table=table(['子空间维数','配对差分：教师增益保留','双SVD残差：该维搜索最佳','同维随机：三种子范围'],dimension['rows'],left=()),
        dimension_retention_figure=figure('teacher_gain_by_dimension.svg','图3｜复用第五批原维数曲线：逐场景归一化配对差分、双SVD该维搜索最佳，以及同维随机三种子的中位与范围。横轴为维数，纵轴为同剂量教师PDMS增益保留率，取S0／S1总体增量比的较小值。图覆盖8—256维，表列原报告的代表维数；均为已知教师方向的表达诊断。'),
        historical_workflow=figure('historical_teacher_workflow.svg','历史工作流原图：先构造离线教师，再将实际轨迹与表征作为学生目标。它对应今天两条路线中的参数化分支，已不代表整个项目只有这一条路径。'),
        local_distillation=figure('historical_local_distillation.svg','复用历史局部蒸馏结构图：更新视觉第24层、语言第1／5层，在三个局部位置监督。该实验已完成；图示使用旧四位置R2库，不能当作新D48专家库已完成蒸馏。'),
        six_libraries=table(['方案','完整训练PDMS','相对Base','完整测试PDMS','相对Base'],sixrows),
        phase1_table=table(['组别','冻结库／目标','TRAIN增益','CONF增益','TEST PDMS','TEST增益'],p1rows,left=(1,)),
        phase2_table=table(['已测代表 · 同为第三轮／零门槛','TEST PDMS','相对Base'],phase2key),
        core_table=table(['读取机制 · 第三轮／零门槛','无候选轨迹：ΔPDMS','有候选轨迹：ΔPDMS','加入候选后的变化'],core_rows),
        seed_table=table(['训练种子','中部LoRA','中部LoRA＋候选','候选的配对增量'],seedrows,left=()),
        seed_mean=f'{seed["paired_difference_mean"]:+.4f}',
        interaction_table=table(['交互项 · TEST第三轮／零门槛','差中之差','会话95%区间','多重校正p'],interrows),
        further_combinations=table(['联合配置 · 第三轮／零门槛','TEST PDMS','相对Base'],common_epoch_rows),
        head_controls=table(['评分结构 · 第三轮／零门槛','TEST增益'],headrows),
        full_token_table=table(['完整场景读取 · 同第三轮','具体设计','TEST PDMS','相对Base'],fulltoken_rows,left=(0,1)),
        full_fit_table=table(['同一权重／零门槛','完整TRAIN增益','完整TUNE增益','完整TEST增益'],fit_rows),
        full_fit_groups=table(['同一后部LoRA＋候选权重','TRAIN例数','TRAIN组内增益','TEST例数','TEST组内增益'],group_rows),
        short_expert_table=table(['固定原启用范围 · 仅续一轮','TRAIN增益','TUNE增益','TEST增益'],study_rows),
        joint_permutation_table=table(['侧输入置换 · 同一冻结联合权重','TEST增益','相对原始配对'],permutation_rows),
        phase3_train_views=str(train['completed_views']),
        main_weights=table(['路线','TUNE选定步数','冻结门槛视图','TEST PDMS','相对Base'],primary,left=(0,)),
        stage3_scope=table(['研究问题','登记训练数','训练已完成','本稿状态'],wave_status,left=(0,3)),
        decision_table=table(['决策条件','保持／允许改变什么','TEST PDMS','比实际路由多拿'],diagrows,left=(0,1)),
        crossed_table=table(['固定模块交叉 · 无特权','TEST PDMS','相对原启用模块父方案'],crossrows),
        sources=table(['证据用途','原始文件（路径）','SHA256前16位'],source_rows,left=(0,1)),
    )
    template=(TASK/'code/report_template.html').read_text()
    for key,value in substitutions.items():template=template.replace('{{'+key+'}}',value)
    assert not re.findall(r'\{\{[a-zA-Z0-9_]+\}\}', template)
    target=OUT/'representation_repair_briefing.html'
    target.write_text(template)
    print(json.dumps(dict(status='DRAFT_WRITTEN',path=str(target),bytes=target.stat().st_size,
                          source_capture=manifest['captured_at'],phase3_TEST_views=p3['completed_views']),ensure_ascii=False))


if __name__=='__main__':main()
