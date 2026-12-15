"""Build the task report from checked records, including single-camera paired diagnostic results."""
import base64
from html import escape
from pathlib import Path
from collections import Counter
from cohort import TASK, REC, WORK, AUDIT, read, digest, lines, save

OUT=TASK.parent/'doc/work-output'/TASK.name
LINK='../../../'+TASK.name+'/'
GROUPS=('RETAIN','CHECK','ISOLATE')
NAMES={
 'I-1':'道路障碍','I-2':'施工区域','I-3':'其他交通事件',
 'C-1':'追尾','C-2':'侧面碰撞','C-3':'侧面剐蹭','C-4':'多车事故','C-5':'路口事故',
 'C-7':'正面碰撞','C-8':'倒车事故','R-1':'行人','R-2':'自行车','R-3':'微出行工具','R-4':'动物',
 'V-1':'红灯与停车标志','V-2':'未让行','V-3':'不安全变道','V-6':'跟车过近','V-8':'违规转向',
 'V-9':'堵塞路口','V-10':'不安全汇入'}
COST={'pixels-r1':('像素检查',4066),'tracks':('光流与标志',4066),'feat-smoke':('CLIP 与 DINOv2 冒烟',96),
      'feat-rest':('CLIP 与 DINOv2 余量',3970),'vl-smoke':('Qwen 整图问答',96),
      'focus-smoke':('Qwen 双图问答冒烟',96),'focus-rest':('Qwen 双图问答余量',1415),
      'super-riders-r1':('Super 骑行专项',289),'condition16':('修订条件生成试验',16)}


def image(path):
    return 'data:image/jpeg;base64,'+base64.b64encode(path.read_bytes()).decode('ascii')


def tr(*cells):
    return '<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>'


def ratio(a,b):
    return f'{a} / {b}　{a/b:.0%}' if b else '—'


def chart(summary):
    ranking=read(TASK/'inputs/navsafe-ranking-7000.json')['ranking']
    rows=[]
    for entry in ranking:
        k=entry['category']
        if k not in summary['category']:
            continue
        c=summary['category'][k]
        n=sum(c.values())
        bar=''.join(f'<i class="{g}" style="width:{100*c.get(g,0)/n:.3f}%"></i>' for g in GROUPS)
        rows.append(tr(k+'　'+NAMES[k],f"{entry['mean_ds']:.2f}",n,*(c.get(g,0) for g in GROUPS),
                       f'<div class="bar">{bar}</div>',f"{100*c.get('RETAIN',0)/n:.1f}%"))
    return ''.join(rows)


def pairs():
    records=read(REC/'paired.json')
    details=read(REC/'pair-assessment.json')
    assert len(records)==len(details)==16
    evidence=[]
    for i,(r,item) in enumerate(zip(records,details,strict=True)):
        assert r['sample_id']==item['sample_id']
        evidence.append(f'''<details><summary>{r['number']}　{r['category']}　{escape(item['result'])}</summary>
        <p>{escape(item['note'])}</p><img loading="lazy" alt="上为原生成，下为新生成" src="{image(REC/f'paired/{i:02}.jpg')}">
        <small>{r['sample_id']}　{r['camera']}　<a href="{LINK}work/phase4/condition-test/run/rendered/{r['sample_id']}--{r['camera']}.mp4">查看复验成片</a></small></details>''')
    return ''.join(evidence)


def main():
    verified=read(REC/'verified.json')
    for key,sha in verified['sha256'].items():
        assert digest(REC/key)==sha
    stats=read(REC/'summary.json')
    jobs=read(REC/'resources.json')
    step=stats['stages']
    method_names={'baseline':'原筛查','script':'脚本与轻量视觉','automatic':'融合复核'}
    matrices=''
    for key,section in [('calibration','校准'),('blind','独立抽检')]:
        for f,name in method_names.items():
            c=stats['holdout'][key][f]
            good,bad,unknown=c['RETAIN'],c['ISOLATE'],c['CHECK']
            matrices+=tr(section+' · '+name,ratio(bad.get('RETAIN',0),sum(bad.values())),
                ratio(good.get('ISOLATE',0),sum(good.values())),ratio(good.get('RETAIN',0),sum(good.values())),
                ratio(unknown.get('RETAIN',0),sum(unknown.values())),sum(x.get('CHECK',0) for x in c.values()))
    routing=''
    for k,name in [('NO_ALERT','无告警'),('REVIEW','识别不确定'),('HOLD','强告警')]:
        c=stats['old_to_new'][k]
        routing+=tr(name,sum(c.values()),*(c[g] for g in GROUPS))
    routing+=tr('合计',stats['n'],*(step['final'][g] for g in GROUPS))
    costs=''
    qa=0
    for item in jobs:
        key=item['task'].removeprefix('wm2-p4-1215-')
        label,n=COST[key]
        secs=item['seconds']
        hours=item['ppu_hours']
        if key!='condition16':
            qa+=hours
        allocation=str(item['cards'])+' 卡' if item['cards'] else str(item['cpus'])+' 核'
        costs+=tr(label,n,allocation,f'{secs:.1f}',f'{hours:.3f}',f'{1000*hours/n:.2f}' if hours else '—')
    validation=read(REC/'paired-conclusion.json')
    values=dict(ROOT=LINK,ROUTING=routing,CASES=chart(stats),MATRIX=matrices,COSTS=costs,
        QA=f'{qa:.2f}',TRIAL=f"{sum(i['ppu_hours'] for i in jobs)-qa:.2f}",
        PAIRNOTE=escape(validation['summary']), PAIRS=pairs(), B0=image(REC/'blind-0.jpg'),B8=image(REC/'blind-8.jpg'),
        BAD=image(AUDIT/'03.jpg'),GOOD=image(AUDIT/'35.jpg'),FAIL=image(AUDIT/'34.jpg'))
    template=Path(__file__).with_name('report.html').read_text()
    for k,v in values.items():
        template=template.replace('@@'+k+'@@',v)
    assert '@@' not in template
    OUT.mkdir(parents=True,exist_ok=True)
    pending=OUT/'report.tmp'
    pending.write_text(template)
    pending.replace(OUT/'report.html')
    print(OUT/'report.html')


if __name__=='__main__':
    main()
