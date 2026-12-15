"""Documentation-only synthesis through completed Batch 7; immutable source snapshots."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import base64
import hashlib
import html
import json
import re
import statistics
from bs4 import BeautifulSoup

ROOT = Path('/mnt/workspace/ReCogDrive')
TASK = ROOT / '1027-representation_research_briefing'
SRC = TASK / 'sources/v5_batch7_complete'
OUT = ROOT / 'doc/work-output/1027-representation_research_briefing/representation_repair_briefing.html'
TABLES = {}
FACTS = {}


def load(name):
    return json.loads((SRC / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(key, headers, rows, left=(0,), source=None):
    TABLES[key] = dict(headers=headers, rows=rows, left=list(left), source=source)
    def row(values, tag):
        return '<tr>' + ''.join(f'<{tag} class="{"left" if i in left else "center"}">{v}</{tag}>' for i, v in enumerate(values)) + '</tr>'
    return f'<div class="table-wrap"><table data-evidence="{key}"><thead>{row(headers, "th")}</thead><tbody>' + ''.join(row(r, 'td') for r in rows) + '</tbody></table></div>'


def fact(key, value, source, digits=4, suffix=''):
    rendered = f'{value:.{digits}f}{suffix}'
    FACTS[key] = dict(value=value, display=rendered, source=source)
    return f'<span data-fact="{key}">{rendered}</span>'


def copied_table(key, soup, section, needle, left=(0,), keep=None, columns=None, headers=None, rename=None):
    candidates = [t for t in soup.find(id=section).find_all('table') if needle in t.get_text(' ', strip=True)]
    assert candidates, (section, needle)
    t = candidates[0]
    raw = [[c.get_text(' ', strip=True) for c in r.find_all(['th', 'td'])] for r in t.find_all('tr')]
    rows = raw[1:]
    if keep is not None:
        rows = [r for r in rows if keep(r)]
    cols = columns or list(range(len(raw[0])))
    selected = [[r[i] for i in cols] for r in rows]
    if rename:
        for r in selected:
            r[0] = rename.get(r[0], r[0])
    source = dict(report=soup._source_name, section=section, match=needle, raw_headers=raw[0], raw_rows=rows,
                  columns=cols, rename=rename or {})
    return table(key, headers or [raw[0][i] for i in cols], selected, left, source)


def section_copy(soup, name, number):
    # Preserve original approved HTML bytes, including void-tag formatting.
    raw = (SRC / soup._source_name).read_text()
    sec = re.search(r'<section\s+id="'+re.escape(name)+r'"[^>]*>[\s\S]*?</section>',raw).group()
    return re.sub(r'(<span class="index">).*?(</span>)', lambda m: m[1]+f'{number:02d}'+m[2], sec, count=1)


def figure_from(soup, section, match):
    return str(next(f for f in soup.find(id=section).find_all('figure') if match in f.get_text()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--revise-draft', action='store_true')
    args = ap.parse_args()
    assert args.revise_draft, 'Explicit user-authorized report revision required'
    previous = SRC / 'briefing_v4.html'
    if OUT.exists():
        known = {sha(previous), json.loads((TASK/'analysis/VALIDATION.json').read_text())['sha256']}
        marker = TASK/'analysis/BUILD_V5_RECORD.json'
        if marker.exists():
            known.add(json.loads(marker.read_text())['sha256'])
        assert sha(OUT) in known, 'Current report changed outside the recorded draft builder'
    assert (TASK/'revisions/v5_batch7_complete/representation_repair_briefing.html').read_bytes() == previous.read_bytes()
    manifest = load('MANIFEST.json')
    for item in manifest['sources']:
        assert sha(Path(item['snapshot'])) == item['sha256'], item['name']
    soups = {}
    for name in ['briefing_v4.html', 'batch6.html', *[f'batch7_s{i}.html' for i in range(1,5)]]:
        soups[name] = BeautifulSoup((SRC/name).read_text(), 'html.parser')
        soups[name]._source_name = name
    old, b6 = soups['briefing_v4.html'], soups['batch6.html']
    b1,b2,b3,b4 = [soups[f'batch7_s{i}.html'] for i in range(1,5)]
    dec = load('stage4_decisions.json')
    acceptance = load('stage4_acceptance.json')
    ledger = load('stage4_ledger.json')
    base = acceptance['populations']['TEST']['Base_PDMS']
    best = load('batch7_stage1_closeout.json')['ordinary_best_observed']
    def decision_rows(mode, population='TEST'):
        rr = [r for r in dec['rows'] if r['family']=='P4_COMBINED' and r['mode']==mode and r['population']==population and r['endpoint']=='main' and r['kind']=='U9']
        assert len(rr)==3
        return rr
    def mean(mode, population='TEST'):
        return statistics.mean(r['PDMS'] for r in decision_rows(mode, population))
    diagnostic = mean('GT_BOTH')
    u9 = next(r for r in ledger['rows'] if r['name']=='U9_FULL' and r['population']=='TUNE')
    b = next(r for r in load('stage4_boundaries.json')['rows'] if r['population']=='TUNE' and r['subset']=='all_DAC_different')
    match_rows = []
    names = [('NONE','不增加道路／碰撞关系','普通输入'),
             ('ROAD_FIELD','模型自己预测的道路关系','普通输入'),
             ('BOTH_FIELD','模型自己预测的道路＋碰撞','普通输入'),
             ('GT_ROAD','准确道路关系','特权诊断'),
             ('GT_BOTH','准确道路＋真实碰撞评分','特权诊断')]
    for mode, label, kind in names:
        match_rows.append([label,f'{mean(mode):.4f}',f'{mean(mode)-base:+.4f}',kind])
    evidence_table = table('facts_same_head',['同一评分族，只更换关系材料','TEST PDMS','相对Base','结果性质'],match_rows,left=(0,3),
        source=dict(json='stage4_decisions.json',family='P4_COMBINED',modes=[m[0] for m in names],endpoint='main',kind='U9',population='TEST',aggregate='mean_three_head_seeds'))
    corrected = []
    for a,bb,label in [('GT_ROAD','ROAD_FIELD','真道路替换预测道路'),('GT_BOTH','GT_ROAD','真道路基础上再给真实碰撞结果')]:
        r = next(r for r in dec['comparisons'] if r['family']=='P4_COMBINED' and r['a']==a and r['b']==bb and r['population']=='TEST' and r['endpoint']=='main' and r['kind']=='U9')
        corrected.append([label,f'{r["mean"]:+.4f}',f'[{r["session_bootstrap_95"][0]:+.4f}, {r["session_bootstrap_95"][1]:+.4f}]',f'{r["Holm_p"]:.4f}'])
    comps = table('facts_comparisons',['同头配对比较','平均增量','会话95%区间','多重比较校正p'],corrected,
        source=dict(json='stage4_decisions.json',field='comparisons',family='P4_COMBINED',endpoint='main',kind='U9',population='TEST'))
    score_dump=[]
    for mode,label,kind in names:
        score_dump.append([label,*[f'{mean(mode,p):.4f}' for p in ['TRAIN','TUNE','TEST']],kind])
    all_pop = table('facts_all_pop',['关系材料','TRAIN','TUNE','TEST','性质'],score_dump,left=(0,4),
        source=dict(json='stage4_decisions.json',modes=[n[0] for n in names],family='P4_COMBINED',aggregate='mean_three_head_seeds'))

    common = json.loads((TASK/'sources/phase3_final_v1/phase3_common_final_fit.json').read_text())
    train = [[{'A20':'非线性记忆读取','A11':'中层辅助LoRA＋候选计划'}[r['name']],
              *[f'{r[k]:+.4f}' for k in ['TRAIN_gain','TUNE_gain','TEST_gain']]] for r in common['rows']]
    # This matched-weight row was already bound to final B6 structured evidence in v4.
    fit_old = next(t for t in old.find(id='diagnosis').find_all('table') if '完整TRAIN增益' in t.get_text())
    late = [[c.get_text(' ',strip=True) for c in tr.find_all('td')] for tr in fit_old.find_all('tr')[1:]][-1]
    train.append(['后层辅助LoRA＋候选计划',*late[1:]])
    fit_table = table('batch6_fit',['同一权重的完整集比较','TRAIN增益','TUNE增益','TEST增益'],train,
                      source=dict(json='../phase3_final_v1/phase3_common_final_fit.json',historical_table='briefing_v4.html#diagnosis'))
    bounds = json.loads((TASK/'sources/phase3_final_v1/best_decision_diagnostic.json').read_text())['results']
    bound_rows=[]
    for key,label in [('actual','实际普通路由'),('perfect_enable_only','保留首选专家，完美决定用不用'),('perfect_expert_only','保留启用范围，完美选择非Base专家'),('perfect_enable_and_expert','是否启用、选哪个都事后最优')]:
        r=bounds[key];bound_rows.append([label,f'{r["PDMS"]:.4f}',f'{r["increment_vs_actual"]:+.4f}','普通' if key=='actual' else '特权纠正'])
    bound_table=table('decision_bounds',['对第六批同一最高观察权重做诊断','TEST PDMS','相对实际多拿','性质'],bound_rows,left=(0,3),source=dict(json='../phase3_final_v1/best_decision_diagnostic.json',field='results'))
    ledger_table = table('regret_ledger',['一次选错少拿多少分','TUNE场景数','占全部可补回差距'],
          [[f'≥ {k} 分',str(u9['thresholds'][k]['scenes']),f'{100*u9["thresholds"][k]["regret_share"]:.2f}%'] for k in ['1','5','20']],
          source=dict(json='stage4_ledger.json',name='U9_FULL',population='TUNE',field='thresholds'))

    elapsed = datetime.fromisoformat(manifest['captured_at']).astimezone(timezone(timedelta(hours=8)))
    definitions = [
      ['第六批：可行性与广泛设计','三阶段完整报告；234个已完成登记配置、2个正式暂缓配置','检查查询、读取、目标、数据与联合设计；不把检查点和门槛视图当独立实验'],
      ['第七批阶段一：拆任务与补事实','六组机制实验及必要复验','二选一、辅助重编码、逐点读取、当前／未来几何、普通关系学习'],
      ['第七批阶段二：能力与验收','关系目标、独立推荐／验收、真值／预测替换','三折材料、关键三种子；固定提案的验收复验不等于全链路复验'],
      ['第七批阶段三：干预后评分','35个正式旁路模型（23普通、12特权）','实际修复状态、后果分项监督、对应诊断、增强力度迁移'],
      ['第七批阶段四：代理与精度','119个正式／折外／有界拟合配置','几何与评分对齐、关系能力、空间读取及匹配评分；另有15个小头冒烟'],
    ]
    scope_table=table('scope',['研究范围','完成情况','本稿如何使用'],definitions,left=(0,1,2),source='batch6 overview and Batch7 closeout/report snapshots')
    source_rows=[]
    labels={'briefing_v4.html':'原汇报／保留的前置研究与历史图示','batch6.html':'第六批完整三阶段结果','batch7_s1.html':'第七批：任务拆解与事实价值','batch7_s2.html':'第七批：关系学习、推荐与验收','batch7_s3.html':'第七批：候选状态评分与后果监督','batch7_s4.html':'第七批：代理对齐与关键精度'}
    for item in manifest['sources']:
        if item['name'] not in labels:continue
        label=labels[item['name']]
        provenance_path = item['snapshot'] if item['name']=='briefing_v4.html' else item['source']
        source_rows.append([f'<span id="src-{item["name"].split(".")[0]}">{label}</span>',html.escape(str(Path(provenance_path).relative_to(ROOT))),f'<code>{item["sha256"][:16]}…</code>'])

    sub = dict(
      style=old.find('style').get_text(),
      framework=section_copy(old,'framework',1),transition=section_copy(old,'transition',2),
      paired=section_copy(old,'paired',3),library=section_copy(old,'library',4),distillation=section_copy(old,'distillation',12),
      route_diagram=figure_from(old,'route','ROUTE'),
      date=elapsed.strftime('%Y-%m-%d %H:%M'),
      base=fact('base',base,'stage4_acceptance.json/populations/TEST'),
      best=fact('ordinary_best',best['PDMS'],'batch7_stage1_closeout.json/ordinary_best_observed'),
      best_gain=f'{best["gain"]:+.4f}',
      diagnostic=fact('diagnostic',diagnostic,'stage4_decisions.json/P4_COMBINED/GT_BOTH mean three heads'),
      facts_table=evidence_table,facts_stats=comps,facts_all_pop=all_pop,
      all_matching=copied_table('all_matching',b4,'pdms','匹配评分族／材料',left=(0,5)),
      road_control=copied_table('road_control',b2,'facts','无外部几何',keep=lambda r:r[0] in ['无外部几何','真实道路','真实对象','真实道路＋对象'],columns=[0,1,2,3,5],left=(0,4)),
      bounds=bound_table,ledger=ledger_table,
      rare_fraction=fact('rare_fraction',100*u9['thresholds']['20']['scenes']/17475,'stage4_ledger.json/U9_FULL TUNE',2,'%'),
      boundary=fact('boundary_median_cm',100*b['min_abs_clearance_quantile_m'][2],'stage4_boundaries.json/TUNE/all_DAC_different',1,'厘米'),
      alignment=copied_table('alignment',b4,'alignment','真实越界漏报率'),
      anchors=copied_table('anchors',b4,'alignment','预测锚点＋预测差分'),
      aligned_stats=copied_table('aligned_stats',b4,'alignment','ROLL_TP'),
      road_ability=copied_table('road_ability',b4,'road','纯关系模型',columns=[0,2,3],headers=['纯关系模型：多次训练的平均','道路点距离误差（米）','候选间变化误差（米）'],rename={'计划／专家先验':'只看计划，不读场景','加入末层场景 Token':'同时读取场景Token','共享道路场、移除候选身份':'从同一份场景预测共享道路场'}),
      road_full=copied_table('road_full',b4,'road','纯关系模型'),
      road_stats=copied_table('road_stats',b4,'road','关键误差减少'),
      difference=copied_table('difference',b2,'ability','DIFF / PURE'),
      swap=copied_table('swap',b4,'road','CAND / scene_swap'),
      collision=copied_table('collision',b4,'objects','NC纯目标'),
      objects=copied_table('objects',b4,'objects','object_future − NONE'),
      spatial=copied_table('spatial',b4,'spatial','匹配空间读取材料'),
      spatial_stats=copied_table('spatial_stats',b4,'spatial','BRIDGE 相对 NATIVE'),
      projectability=copied_table('projectability',b4,'spatial','both_min_points_projectable'),
      accept=copied_table('accept',b2,'accept','U9_FULL',keep=lambda r:r[0] in ['U9_FULL','R0_TUNE_THRESHOLD','V_HEAD_mse','V_ROUTE_EPORT_V2','V_COND','R2_SHARED','R2_INDEPENDENT'],columns=[0,3,4],rename={'U9_FULL':'直接九选一','R0_TUNE_THRESHOLD':'先选专家，再用冻结门槛决定','V_HEAD_mse':'独立小头验收','V_ROUTE_EPORT_V2':'独立ROUTE验收','V_COND':'读提案后的查询验收','R2_SHARED':'两个任务共享查询','R2_INDEPENDENT':'两个任务独立查询'}),
      post=copied_table('post',b3,'latent','L_ID_MLP_CTX2',columns=[0,3,4],rename={'L_ID_MLP_CTX2':'原状态＋专家身份／共享MLP','L_POST_MLP_CTX2':'实际修复后状态／共享MLP','L_ID_QUERY_CTX2':'原状态＋专家身份／注意力读取','L_POST_QUERY_CTX2':'实际修复后状态／注意力读取'}),
      post_stats=copied_table('post_stats',b3,'latent','L_POST_QUERY_CTX2_three_seeds'),
      outcome=copied_table('outcome',b3,'outcome','候选差分MSE相对恒零下降'),
      material_use=copied_table('material_use',b3,'memory','查询描述符'),
      material_interaction=copied_table('material_interaction',b3,'relations','GT−NONE / ID'),
      fit=fit_table,
      b6scope=copied_table('b6scope',b6,'overview','登记／行数',left=(0,2)),
      b6primaries=copied_table('b6primaries',b6,'all_results','主步数'),
      b6seeds=copied_table('b6seeds',b6,'joint','COMMON_FINAL_EPOCH3',left=(0,1)),
      b7simple=copied_table('b7simple',b1,'simple','独立八头平均'),
      b7point=copied_table('b7point',b1,'encoding','逐点−整条',left=()),
      b7prefix=copied_table('b7prefix',b1,'encoding','相同第3轮预算'),
      scope=scope_table,
      sources=table('sources',['证据用途','源文件（工作区相对路径）','SHA256前16位'],source_rows,left=(0,1)),
      boundary_stats=copied_table('boundary_stats',b4,'pdms','配对比较（主权重、九选一）'),
    )
    template=(TASK/'code/briefing_v5_template.html').read_text()
    for k,v in sub.items():template=template.replace('{{'+k+'}}',str(v))
    assert not re.findall(r'\{\{\w+\}\}',template)
    report_data=dict(revision='v5_batch7_complete_research_logic',captured_at=manifest['captured_at'],
        scope='Complete Batch 6 three stages and Batch 7 four stages; documentation only',
        no_experiments_or_monitoring=True, facts=FACTS,tables=TABLES,
        manifest=str(SRC/'MANIFEST.json'),historical_sources=['sources/MANIFEST.json','sources/phase3_final_v1/MANIFEST.json'],
        ordinary_best=best,privileged_diagnostic_PDMS=diagnostic,
        ordinary_best_is_exploratory=True,head_seeds_are_not_full_chain_repeats=True)
    (TASK/'analysis/REPORT_DATA.json').write_text(json.dumps(report_data,ensure_ascii=False,indent=2))
    OUT.write_text(template)
    (TASK/'analysis/BUILD_V5_RECORD.json').write_text(json.dumps(dict(status='BUILT_PENDING_VALIDATION',sha256=sha(OUT),report=str(OUT)),indent=2))
    print(json.dumps(dict(status='REPORT_UPDATED',path=str(OUT),bytes=OUT.stat().st_size,
                         sha256=sha(OUT),tables_bound=len(TABLES)),ensure_ascii=False))


if __name__=='__main__':main()
