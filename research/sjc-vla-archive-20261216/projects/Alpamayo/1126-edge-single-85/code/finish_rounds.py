"""Finalize verified rounds and release a separately pre-registered follow-up only if necessary."""
import subprocess
import sys
import time
from checkpoint import TASK,read,save,now
from final_round3 import RULE,choose,launch
from watch_visual import until
R=TASK/'records'
def script(name,*args):
    subprocess.run([sys.executable,'-B',TASK/'code'/name,*args],check=True)
def finish(name):
    dest=R/name/'fulltest';required=[dest/'v1.json',dest/'v2.json',dest/'direct16.json']
    queue=list(dest.glob('edge85*.json'))
    until('fulltest and actual hardware '+name,required,queue,'formal-finish-live.json')
    script('final_comparison.py',name);script('accept_full.py',name)
    result=read(dest/'ACCEPTED.json');active=read(TASK/'ACTIVE.json')['id']
    if active!=name and active in ('v008-original-residual','v009-original-large','v010-original-visual','v011-original-mirror'):
        current=R/active/'fulltest/comparison.json'
        if current.exists():
            old=read(current)['metrics'];improved=all(result['metrics'][v]['score']>old[v]['overall']['calibrated'] for v in ('1','2'))
            if improved or (result['both_above_85'] and not read(current)['both_scores_above_85']):
                why='完整 NAVTEST 三种子双版计分与 16 卡端到端复核通过。PDMS / ePDMS '+ ' / '.join(f"{result['metrics'][v]['score']:.3f}" for v in ('1','2'))+'。'
                script('checkpoint.py','activate',name,'--reason',why)
    for f in ('index.py','audit_archives.py','publish_report.py'):script(f)
    return result

def main():
    choices=read(R/'round2-cohorts/SELECTION.json')['candidates']
    while True:
        names=[n for n in choices if (R/n/'fulltest/FREEZE.json').exists()]
        if names:break
        time.sleep(30)
    assert len(names)==1;previous=names[0];first=finish(previous)
    if first['both_above_85']:
        save(R/'formal-rounds.json',dict(utc=now(),status='verified_target',winner=previous,scope='full NAVTEST + direct16'));return
    rule=read(RULE)
    while not all((R/n/'selection.json').exists() for n in rule['candidates']):
        save(TASK/'work/formal-finish-live.json',dict(utc=now(),stage='next independent development round',
           available=[n for n in rule['candidates'] if (R/n/'selection.json').exists()]))
        time.sleep(45)
    candidate=choose(previous)
    if not candidate:
        save(R/'formal-rounds.json',dict(utc=now(),status='further_development_needed',previous=previous,reason='No new candidate improved the predeclared training-side ranking.'));return
    name,dest=candidate;launch(name,dest);result=finish(name)
    save(R/'formal-rounds.json',dict(utc=now(),status='verified_target' if result['both_above_85'] else 'further_development_needed',winner=name,previous=previous))
if __name__=='__main__':
    try:main()
    except Exception as e:
        save(TASK/'work/formal-finish-error.json',dict(time=now(),error=repr(e)));raise
