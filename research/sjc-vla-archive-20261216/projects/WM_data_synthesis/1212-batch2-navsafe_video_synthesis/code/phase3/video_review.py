"""Compile local inspection evidence and a reversible routing list for the frozen cohort."""
from base64 import b64encode
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from common import REC, TASK, digest, emit, lines, read, save_json


OUT = REC / 'video-audit'
RESULT = {'RETAIN': '保留候选', 'CHECK': '待核对', 'ISOLATE': '建议隔离'}
STATUS = {'NO_ALERT': '无告警', 'REVIEW': '识别不确定', 'HOLD': '强告警'}
GROUP = {
    'NO_ALERT': '无告警',
    'REVIEW_gain_only': '各目标首选类别都对，至少一个分数未提高',
    'REVIEW_barrier_cone': '识别不确定，仅护栏与锥桶错分',
    'HOLD_barrier_cone': '强告警，仅护栏与锥桶错分',
    'REVIEW_other': '其余识别不确定',
    'HOLD_other': '其余强告警',
    'ASSEMBLY_REJECT': '装配排除',
}
FOCUS = {
    'R-2': '核对骑手正背面、同向骑行及重影',
    'R-3': '核对轮式底盘、接地、绿篱遮挡及运动',
    'R-4': '核对动物轮廓、接近方向与决策前可见性',
    'R-1': '核对行人肢体、遮挡与横穿方向',
    'I-2': '按整个施工区域检查封闭范围、工人及设施稳定性',
    'I-1': '核对障碍物的实际占道边界及与前车的区别',
    'I-3': '核对占道位置、车体朝向和可通过间隙',
    'V-8': '核对禁令箭头、支撑和跨视角一致性',
    'C-8': '核对车头朝向及倒车驶出空间',
}


def focus(row):
    if row['rejected']:
        return row['rejected']
    if row['category'] in ('C-2','C-5','V-2'):
        return '核对横向来车朝向、路缘接地和跨相机一致性'
    return FOCUS.get(row['category'], '核对车辆相对运动、接地与遮挡关系')


def media(path, mime):
    return 'data:' + mime + ';base64,' + b64encode(path.read_bytes()).decode('ascii')


def stats_table(counts):
    table = '<table><tr><th>抽样组</th><th>条数</th><th>保留候选</th><th>待核对</th><th>建议隔离</th></tr>'
    for name, tally in counts.items():
        cells = ''.join(f'<td>{tally[key]}</td>' for key in RESULT)
        table += f'<tr><td>{escape(name)}</td><td>{sum(tally.values())}</td>{cells}</tr>'
    return table + '</table>'


def routing(rows, notes, direction):
    projected = []
    for row in rows:
        sid = row['sample_id']
        item = dict(sample_id=sid, shard=row['shard'], category=row['category'],
                    original_status=row['status'], stratum=row['stratum'], focus=focus(row))
        if row['rejected']:
            item['route'] = 'ASSEMBLY_REJECT'
        elif sid in notes:
            item.update(route='SPOT_'+notes[sid]['verdict'], evidence=notes[sid])
        elif sid in direction:
            route = 'SPOT_ISOLATE' if direction[sid]['direction'] == 'FRONT' else 'CHECK_RIDER'
            item.update(route=route, evidence=direction[sid])
        elif row['stratum'] == 'HOLD_other':
            item['route'] = 'HOLD_FOR_REVIEW'
        elif row['stratum'].endswith('barrier_cone'):
            item['route'] = 'CHECK_WORKZONE'
        elif row['status'] == 'REVIEW':
            item['route'] = 'CHECK_GAIN' if row['stratum'] == 'REVIEW_gain_only' else 'CHECK_CLASS'
        elif row['category'] == 'R-2':
            item['route'] = 'CHECK_RIDER'
        else:
            item['route'] = 'CHECK_EVENT'
        projected.append(item)
    emit(OUT / 'routing.jsonl', projected)
    return Counter(r['route'] for r in projected)


def card(row, note, proof):
    n = row['number']
    sid = row['sample_id']
    assert n == proof['number'] == note['number'] and sid == proof['sample_id'] == note['sample_id']
    tag = note['verdict']
    group = '补查' if row.get('targeted') else '分层'
    actors = ' · '.join(f"{a['expected']} → {a['top']}" for a in row['actors'])
    links = '　'.join(f'<a href="../../../{escape(v["file"])}">{v["camera"]} 成片</a>' for v in proof['videos'])
    return f'''<article data-status="{row['status']}" data-result="{tag}" data-cat="{row['category']}" id="s{n}">
    <h3>{n:02}　{row['category']}　<span class="{tag}">{RESULT[tag]}</span></h3>
    <p>{escape(note['observation'])}</p>
    <small>{group} · {GROUP[row['stratum']]}　｜　预期 → 检索首选　{escape(actors)}</small>
    <img loading="lazy" src="{media(OUT/f'{n:02d}.jpg','image/jpeg')}" alt="样本 {n} 训练输入原片、编辑对照与预热抽帧">
    <small>{escape(sid)} · {escape(row['city'])} · {escape(row['behavior'])}　{links}</small></article>'''


def examples(proofs):
    chosen = [(11,0,'前广角 · 橙色皮卡从右侧进入路口'), (11,1,'右前广角 · 同一辆皮卡横穿'),
              (35,0,'强告警 · 围挡被识别为锥桶，施工占道仍清晰'), (3,0,'无告警 · 跟骑标签对应了迎面骑手'),
              (34,0,'强告警 · 行人位置出现发光箱状物'), (33,0,'无告警 · 银车出现在路缘和立柱之间')]
    cells = []
    for n, index, title in chosen:
        video = proofs[n-1]['videos'][index]
        source = media(TASK / video['file'], 'video/mp4')
        cells.append(f'''<figure><video preload="metadata" playsinline controls muted src="{source}"></video>
        <figcaption><a href="#s{n}">{n:02}</a>　{title}</figcaption></figure>''')
    return '<div class="examples">' + ''.join(cells) + '</div>'


def report():
    rows = list(lines(OUT / 'population.jsonl'))
    sample = read(OUT / 'sample.json')
    inspection = read(OUT / 'inspection.json')
    proofs = inspection['items']
    notes = {r['sample_id']:r for r in read(OUT / 'observations.json')}
    direction = {r['sample_id']:r for r in read(OUT / 'rider-observations.json')}
    scores = read(OUT / 'rider-scores.json')['rows']
    ids = {r['sample_id'] for r in rows}
    assert len(ids) == len(rows) == 4074
    assert set(notes) == {r['sample_id'] for r in sample} and not notes.keys() & direction.keys()
    assert list(direction) == [r['sample_id'] for r in scores]
    assert set(direction) <= {r['sample_id'] for r in rows if r['category']=='R-2' and r['stratum']=='NO_ALERT'}
    status = {name:Counter() for name in [*STATUS.values(), '补查的无告警样本']}
    strata = {name:Counter() for key,name in GROUP.items() if key!='ASSEMBLY_REJECT'}
    cards = []
    for row, proof in zip(sample, proofs, strict=True):
        note = notes[row['sample_id']]
        key = '补查的无告警样本' if row.get('targeted') else STATUS[row['status']]
        status[key][note['verdict']] += 1
        if not row.get('targeted'):
            strata[GROUP[row['stratum']]][note['verdict']] += 1
        cards.append(card(row, note, proof))
    tested = []
    for row in scores:
        note = direction[row['sample_id']]
        tested.append(dict(**row, **{k:v for k,v in note.items() if k != 'sample_id'},
                           majority_front=row['front_votes'] >= 3))
    observed = Counter(r['direction'] for r in tested)
    hits = sum(r['direction']=='FRONT' and r['majority_front'] for r in tested)
    assert observed['FRONT'] == 4 and hits == 2
    counts = Counter(r['stratum'] for r in rows)
    assert [counts[k] for k in GROUP] == [2962,221,74,161,288,360,8]
    categories = defaultdict(Counter)
    for row in rows:
        categories[row['category']][row['status']] += 1
        categories[row['category']]['rejected'] += int(bool(row['rejected']))
    summary = dict(scope='spot check only, no automatic training approval', population=counts,
                   ratings=status, breakdown=strata, categories=categories, rider_probe=tested,
                   cameras=inspection['videos'], cities=Counter(r['city'] for r in sample),
                   shard_counts=Counter(r['shard'] for r in sample),
                   routing=routing(rows, notes, direction), source=inspection['run'],
                   sha256={p:digest(OUT/p) for p in ['population.jsonl','sample.json','observations.json',
                       'inspection.json','rider-observations.json','rider-scores.json','routing.jsonl']})
    save_json(OUT / 'summary.json', summary)
    cat_rows = ''
    for cat, c in sorted(categories.items(), key=lambda x: -(x[1]['REVIEW']+x[1]['HOLD'])):
        total = sum(c[k] for k in STATUS)
        ratio = (c['REVIEW']+c['HOLD'])/total
        cat_rows += f'''<tr><td>{cat}</td><td>{total}</td><td>{c["NO_ALERT"]}</td><td>{c["REVIEW"]}</td>
        <td>{c["HOLD"]}</td><td>{ratio:.1%}</td><td>{c["rejected"]}</td></tr>'''
    options = ''.join(f'<option>{c}</option>' for c in sorted(categories))
    rider_rows = ''
    for row in tested:
        label = {'FRONT':'迎面特征','BACK':'背向','UNCLEAR':'存疑'}[row['direction']]
        rider_rows += f'''<tr><td>{row['number']}</td><td>{label}</td><td>{row['front_votes']} / 4</td>
        <td class="text">{row['observation']}</td></tr>'''
    html = (Path(__file__).with_name('video_review.html')).read_text()
    for part, value in dict(STATUS=stats_table(status), STRATA=stats_table(strata), CARDS=''.join(cards),
                            CAT_ROWS=cat_rows, OPTIONS=options, RIDER_ROWS=rider_rows,
                            RIDERS=media(OUT/'riders.jpg','image/jpeg'), EXAMPLES=examples(proofs)).items():
        html = html.replace('@@'+part+'@@', value)
    temp = OUT/'index.html.tmp'
    temp.write_text(html)
    temp.replace(OUT/'index.html')
    print(summary['ratings'], summary['routing'])


if __name__ == '__main__':
    report()
