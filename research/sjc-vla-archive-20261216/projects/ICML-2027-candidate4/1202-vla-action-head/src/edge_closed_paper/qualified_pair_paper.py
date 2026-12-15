"""Prepare the manuscript describing one deployed A/B pair with a measured closed-loop result."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

from values import full_navsafe_score

T=Path(__file__).resolve().parents[2]
BASE=T/'runtime/edge-closed-paper/source'
OUT=T/'results/evening-scorecard/closed-deployment'
JOINT='proposal-ensemble-se2-mean'
HARD='human-v2-e40-a00'


def read(p):return json.loads(p.read_bytes())


def ref(p):
    digest=sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            digest.update(block)
    return {'path':str(p.relative_to(T)),'sha256':digest.hexdigest()}


def check(v):
    p=T/v['path']
    if ref(p)['sha256']!=v['sha256']:
        raise ValueError(f'Changed paper source {p}')
    return p


def actual_score(rec,forecast,protocol):
    native=read(check(rec))
    assert native['full_split_covered'] and native['protocol']==protocol
    assert native['scenes']==(5912 if protocol=='navhard' else 12146)
    matches=[k for k,v in native['predictions'].items() if v['sha256']==forecast['sha256']]
    assert len(matches)==1
    return native['models'][matches[0]]


def verify_pair(manifest):
    doc=read(manifest)
    assert doc['production_role_count']==2
    models=read(check(doc['models']))
    assert set(models['roles'])==set(models['readouts'])=={'A','B'} and models['roles']['B']==HARD
    for item in models['programs'].values():
        check(item)
    check(doc['predictor'])
    assets=read(check(models['numeric_assets']))
    assert assets['human_reference_weights_only'] and len(assets['six_geometry_and_score_weights'])==6
    fit=read(T/'records/edge-human-reference-provenance.json')
    assert [v['weights']['sha256'] for v in fit['seeds']]==[v['sha256'] for v in assets['human_reference_weights']]
    b=read(T/'delivery/edge-g2-ab-human-v2hard/shared-models.json')
    assert (models['numeric_assets'],models['readouts']['B'])==(b['numeric_assets'],b['readout']['B'])
    all_parity=manifest.parent/'independent-all-model-parity.json'
    parity=read(all_parity)
    assert parity['exact_same_original_native_outputs']
    attested={}
    for split,count,roles in [('test',12146,('A','B')),('navhard',5912,('B',)),('wod',479,('A','B'))]:
        p=read(check(parity['proofs'][split]))
        assert p['real_observations']==count and p['config']==doc['models'] and set(p['roles'])==set(roles)
        for role,r in p['roles'].items():
            assert r['changed_commands']==0 and r['max_abs_m_or_rad']==0
            check(r['exact_original_native_forecast'])
            attested[split,role]=r['exact_original_native_forecast']
    fields={}
    sources={'pair':ref(manifest),'models':doc['models'],'prediction_parity':ref(all_parity),
             'inputs':models['numeric_assets']}
    for who,entry in doc['official'].items():
        assert entry['model']==models['roles'][who]
    for kind,v in doc['official']['B']['native'].items():
        f=attested['navhard' if kind=='navhard' else 'test','B']
        assert v['forecast']['sha256']==f['sha256']
        m=actual_score(v['native'],f,kind)
        assert abs(m['value']-v['value'])<1e-10
    a=doc['official']['A'];name=a['model']
    v=a['NAVTEST_v1'];v1=actual_score(v['native'],attested['test','A'],'v1')['value']
    assert abs(v1-v['value'])<1e-10
    h=a['HUG_primary'];hg=read(check(h['same_role_HUG']))
    assert (hg['scenes'],hg['reconstructions'],hg['controller'],hg['arm'],hg['devices'])==(436,81,'corrected_heading_v1',name,16)
    assert abs(hg['scores']['hdscore']-h['HD'])<1e-12 and hg['scores']['hdscore']>=.45
    wd=read(check(a['Waymo_native']))
    assert wd['arm']==name and wd['results']['paired']['count']==479
    assert wd['predictions']['sha256']==attested['wod','A']['sha256']
    fields.update(Vone=v1,Hug=h['HD'],Wod=wd['results']['paired']['rfs_overall'])
    sources.update(A_v1=v['native'],A_HUG=h['same_role_HUG'],A_Waymo=a['Waymo_native'])
    if name==JOINT:
        native=T/'runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/native-v2/complete.json'
        fields['Vtwo']=actual_score(ref(native),attested['test','A'],'v2')['value']
        nh_file=T/'runtime/edge-target-explore/ensemble-navhard-exact/accepted.json'
        hn=read(nh_file);assert (hn['requests'],hn['groups'])==(5912,225)
        fields['Hard']=hn['native_score']['value']
        ns=T/'runtime/edge-external/navsafe/ensemble-final-b/matched-full-with-single/complete.json'
        fields['NavSafe']=full_navsafe_score(read(ns),name)
        sources.update(A_v2=ref(native),A_NavHard=ref(nh_file),A_NavSafe=ref(ns))
    return {'sources':sources,'roles':models['roles'],'readouts':models['readouts'],'A':fields,
            'B_native':doc['official']['B']['native'],'shared_rule':models['shared_rule']}


def edit(path,old,new):
    s=path.read_text()
    if s.count(old)!=1:
        raise ValueError(f'Expected one passage in {path.name}: {old[:70]}')
    path.write_text(s.replace(old,new))


def tex(data,source):
    a=data['A'];mode=data['readouts']['A'];name=data['roles']['A']
    joint=name==JOINT
    v1=lambda k,n:format(a[k],f'.{n}f') if k in a else r'\textemdash'
    primary=(r'Policy A, six, human reference, '+('joint' if joint else 'v1')
             +' & '+r'\textbf{'+v1('Vone',3)+'} & '+v1('Vtwo',3)+' & '+v1('Hard',3)
             +' & '+r'\textbf{'+v1('Hug',4)+'} & '+v1('NavSafe',3)+' & '+v1('Wod',3)+r'\\')
    settings={('v1','v2'):'joint v1 and v2 scores',('v1',):'v1 scores'}
    rule=settings[tuple(mode['score_columns'])]+rf", $\epsilon={mode['epsilon']:g}$ and $\alpha={mode['alpha']:.3g}$"
    if mode['alpha']==1/3:rule=rule.replace('0.333','1/3')
    if 'endpoint' in name:
        rule+=r' with the fixed-endpoint time profile of Appendix~\ref{fig:linked_weights}'
    params=(r'\newcommand{\DeployedAVone}{'+v1('Vone',3)+'}\n'+
            r'\newcommand{\DeployedAHug}{'+v1('Hug',4)+'}\n'+
            r'\newcommand{\DeployedARule}{'+rule+'}\n')
    (source/'primary-role-values.tex').write_text(params)
    main=source/'manuscript.tex'
    edit(main,r'\input{epdms-role-values}',r'\input{epdms-role-values}'+'\n'+r'\input{primary-role-values}')
    edit(main,r'With one frozen VLM, six proposal banks and the same reference trained on human trajectories, the v1 setting attains \AVone{} PDMS. A single v2 setting scores \BVtwo{} full ePDMS and \BHard{} linked two-stage ePDMS.',
              r'With one frozen VLM, six proposal banks and the same human-trained reference, one readout scores \DeployedAVone{} PDMS and \DeployedAHug{} closed-loop HUGSIM HD. The v2 readout scores \BVtwo{} full ePDMS and \BHard{} linked two-stage ePDMS.')
    edit(main,'In a joint-score ablation on 436 closed-loop episodes','On 436 closed-loop episodes with joint scores')
    m=source/'human-readout.tex'
    edit(m,r'Policy A uses \AHumanRule{}.',r'Policy A uses \DeployedARule{}.')
    edit(m,r'We also evaluate a joint-score ablation with $K=\{\mathrm{v1},\mathrm{v2}\}$, $\epsilon=.008$ and $\alpha=1/3$. For that ablation,',
           r'For joint scores at $\epsilon=.008$, $\alpha=1/3$,')
    m=source/'edge_heldout.tex'
    lines=m.read_text().splitlines()
    raw_a=next(l for l in lines if l.startswith('Policy A, six, human reference'))
    just_joint=next(l for l in lines if l.startswith('Six proposers, joint scores, $\\alpha=1/3$'))
    hard_v1=raw_a.replace('Policy A, six, human reference, v1','Six proposers, v1 hard selection').replace(r'\textbf{\AVone}',r'\AVone')
    edit(m,just_joint,hard_v1 if joint else just_joint+'\n'+hard_v1)
    edit(m,raw_a,primary)
    table=m.read_text()
    labels={'Original G2 action expert':'F','Three BC reference heads alone':'F','One proposer with those BC references':'C',
            'Six proposers, v1 argmax in each bank':'C','Six proposers, v2 argmax in each bank':'C',
            r'Six proposers, joint scores, $\alpha=0$':'C',r'Six proposers, joint scores, $\alpha=1/3$':'N,H',
            'Six proposers, v1 hard selection':'N','Policy A, six, human reference, joint':'N,H',
            'Policy A, six, human reference, v1':'N,H','Policy B, six, same human reference, v2':'N,R'}
    for name,mark in labels.items():
        table=table.replace('\n'+name+' &','\n'+name+r'\textsuperscript{'+mark+'} &')
    a0=table.index(r'\caption{Native scores')
    a1=table.index('\n',a0)
    caption=(r'\caption{Complete native scores. Within each row the two NAVTEST columns use the same poses. F identifies released or source-fit reference policies. C denotes a matched control in a target-informed ablation. N, R and H indicate NAVTEST, NavHard and HUGSIM data used to choose the readout. '
             r'A and B share six proposal banks and three human-trained references. HD is the first 436-episode execution. The two-run joint one-third and hard means are 0.4553 and 0.4105. Waymo extends four-second plans by one second. NavSafe uses 280 semi-reactive events. Dashes denote unavailable full-suite scores.}')
    m.write_text(table[:a0]+caption+table[a1:])
    edit(m,r'\AControlText{}',r'The v1 hard rule changes at least one bank on 8,729 scenes and scores $-0.046$ $[-0.119,0.020]$ PDMS against the six v1 argmaxes.')
    edit(m,r'\AHugContrast{}',r'The v1 hard readout scores \AHug{} HD.')
    m=source/'closed-updates.tex'
    edit(m,r'On the complete two-stage roster, A reaches \AHard{} and B reaches \BHard{} ePDMS.',
           r'On the complete two-stage roster, hard v1 selection reaches \AHard{} and B reaches \BHard{} ePDMS.')
    m=source/'waymo-native.tex'
    for before,after in [('6.525 RFS for A','6.525 RFS for hard v1 selection'),('6.525 for A','6.525 for hard v1 selection'),('B minus A is','B minus hard v1 selection is')]:
        edit(m,before,after)
    m=source/'human-reference-evidence.tex'
    edit(m,'27.06 ms for A','27.06 ms for hard v1 selection')
    edit(m,'The earlier A and joint-score verification','The earlier hard v1 and joint-score verification')
    edit(m,'The v1 rule was chosen by the largest observed full v1 score. Its interpolation fraction of zero',
           'The highest v1 score in this grid occurred at zero interpolation. That setting')
    m=source/'target_selection.tex'
    edit(m,'Earlier controls and the final pair with a common human-supervised reference.',
           'Earlier controls and two six-proposer readouts with a common human-supervised reference.')
    edit(m,'Policy A, six proposers, human reference','Six proposers, hard v1, human reference')
    m=source/'closed-evidence.tex'
    tag=r'\input{human-reference-evidence}'
    edit(m,tag,tag+'\n'+r'\input{deployment-choice}')
    note=(r'\paragraph{Selection of the two reported policies.} We selected the two deployment settings after observing target-set scores. '
          r'Policy B is a single v2-only rule across NAVTEST and NavHard. Policy A was chosen using v1 PDMS and actual HUGSIM outcomes. '
          r'The reported HUGSIM score belongs to the same physical policy as its v1 submission. ')
    if joint:
        note+=(r'The joint one-third setting scores 93.412 PDMS. Its two registered HUGSIM executions score 0.4520 and 0.4587. '
               r'The v1-only hard setting scores 94.587 PDMS and 0.3962 HD. One-quarter interpolation at the same v1 margin scores 94.195 and 0.4367. ')
    note+=(r'All these settings use the same learned weights. Appendix~\ref{app:six_reference_gain} explains the score tradeoffs. '
           r'We replayed every current-role command from the packaged common forward on all 12,146 NAVTEST observations, both roles on 479 Waymo frames and B on all 5,912 NavHard requests. Each matched the independently evaluated physical command exactly.'+'\n')
    (source/'deployment-choice.tex').write_text(note)


def prepare(path):
    base=T/path
    manifest=base/'exact-model-evidence.json'
    d=verify_pair(manifest)
    dest=T/'runtime'/('paper-'+base.name)
    source=dest/'source'
    source.mkdir(exist_ok=True,parents=True)
    shutil.copytree(BASE,source,dirs_exist_ok=True,ignore=shutil.ignore_patterns('build'))
    tex(d,source)
    (dest/'qualified-pair.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(source, d['A'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('package');args=parser.parse_args();prepare(args.package)
