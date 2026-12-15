"""Finalize the research package only on certified full scores and verified rollback/inference evidence."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit,unquote
import subprocess
import sys
from checkpoint import TASK,ROOT,checked,digest,read,save,verify,now
N='v010-original-visual'
class Links(HTMLParser):
    def __init__(self):super().__init__();self.urls=[];self.ids=set()
    def handle_starttag(self,t,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.add(a['id'])
        if t=='a' and a.get('href'):self.urls.append(a['href'])
        if t=='img' and a.get('src'):self.urls.append(a['src'])
def main():
    if (TASK/'records/native-contract/CONTRACT.json').exists():
        if (TASK/'records/native-contract/EXECUTION-CHANGE.json').exists():
            from persistent_finish import finish
            return finish()
        from native_closeout import main as native_closeout
        return native_closeout()
    rec=TASK/'records';v=rec/N;full=v/'fulltest'
    a=read(full/'ACCEPTED.json');active=read(TASK/'ACTIVE.json')
    assert a['status']=='accepted' and a['both_above_85'] and a['endpoints']==12146 and a['candidate_count']==1
    assert all(min(item['per_seed'].values())>85 for item in a['metrics'].values())
    assert a['archive']==active['sha256']==digest(checked(N)/'CHECKPOINT.json') and active['id']==N
    assert read(rec/'formal-rounds.json')['status']=='verified_target'
    rc=read(rec/'final-rollback-replay.json');assert rc['status']=='accepted' and rc['active_hash']==a['archive']
    assert all(p['max_abs']==0 for p in rc['runs'].values())
    causal=read(v/'causal-input-check.json');assert causal['status']=='accepted' and causal['archive']==a['archive'] and causal['future_rows']==causal['metric_cache_locators']==causal['expert_trajectory_fields']==0
    for p in sorted(ROOT.glob('v*/CHECKPOINT.json')):verify(p.parent.name);assert read(rec/p.parent.name/'smoke.json')['status']=='accepted'
    for st in ('dev2048','confirm3072'):
        assert all(read(v/st/f'v{i}.json')['status']=='accepted' for i in (1,2))
    for f in ('index.py','audit_archives.py','full_figure.py','publish_report.py'):
        subprocess.run([sys.executable,'-B',TASK/'code'/f],check=True)
    report=TASK.parent/'doc/work-output'/TASK.name/'report.html'
    parser=Links();parser.feed(report.read_text())
    local=0
    for u in parser.urls:
        ref=urlsplit(u)
        if ref.scheme:continue
        target=report.parent/unquote(ref.path) if ref.path else report;assert target.exists(),u
        if ref.fragment:
            source=Links();source.feed(target.read_text());assert unquote(ref.fragment) in source.ids,u
        local+=1
    assert '85.58' in report.read_text() and '85.84' in report.read_text()
    assert (TASK.parent/'doc/研究导航.md').read_text().count('work-output/1126-edge-single-85/report.html')==1
    out=dict(status='accepted',closed_utc=now(),goal='Full standard NAVTEST single-output v1.1 PDMS and v2.2 single-stage ePDMS >85',selected=N,
             version_sha256=a['archive'],complete_scientific_acceptance=digest(full/'ACCEPTED.json'),frozen_selection=digest(full/'FREEZE.json'),
             scores={key:item['score'] for key,item in a['metrics'].items()},seeds=a['seeds'],endpoints=a['endpoints'],
             mean_of_complete_seed_scores=True,all_seed_scores_above_85=True,direct16=digest(full/'direct16.json'),
             causal_input_check=digest(v/'causal-input-check.json'),rollback_receipt=digest(rec/'final-rollback-replay.json'),
             version_count=len(read(rec/'archive-audit.json')['versions']),active_pointer=active['id'],
             v016_status='development-only; pre-registered further full test conditioned on round-two missing goal',
             report=str(report.relative_to(TASK.parent)),report_sha256=digest(report),checked_local_report_links=local,
             nodes=['dlc15cu3grkqd5xb','dlczj2mff063pi2o'],resource_policy='Retain the two user-assigned DLCs; project-only workers.')
    trial='v016-visual-axles'
    extra=rec/trial/'fulltest'
    if (extra/'VS_V010.json').exists():
        audit=read(extra/'ACCEPTED.json');pair=read(extra/'VS_V010.json')
        assert audit['status']=='accepted' and audit['version']==trial
        assert audit['endpoints']==a['endpoints'] and audit['seeds']==a['seeds']
        assert pair['parent']==N and pair['trial']==trial and pair['matched_rows_per_metric']==36438
        causal_extra=read(rec/trial/'causal-input-check.json')
        assert causal_extra['status']=='accepted' and causal_extra['archive']==audit['archive']
        content=report.read_text()
        for key in ('1','2'):
            assert abs(pair['metrics'][key]['trial']-audit['metrics'][key]['score'])<1e-8
            assert f"{audit['metrics'][key]['score']:.2f}" in content
        assert 'v016-comparison' in content
        out['v016_status']='user-requested supplemental full evaluation accepted'
        out['supplement']=dict(version=trial,archive=audit['archive'],scores={k:j['score'] for k,j in audit['metrics'].items()},
            parent=N,delta_vs_parent={k:j['delta'] for k,j in pair['metrics'].items()},paired=digest(extra/'VS_V010.json'),
            freeze=digest(extra/'FREEZE.json'),acceptance=digest(extra/'ACCEPTED.json'),physical=digest(extra/'direct16.json'),
            causal=digest(rec/trial/'causal-input-check.json'),
            original_closeout=digest(rec/N/'original-closeout/CLOSEOUT.json'))
    save(TASK/'CLOSEOUT.json',out)
if __name__=='__main__':main()
