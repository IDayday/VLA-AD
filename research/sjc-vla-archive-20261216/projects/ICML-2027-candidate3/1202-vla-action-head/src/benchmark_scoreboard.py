"""Assemble only opened, complete native targets and distinguish input protocols and published comparators."""
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import csv
import json
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

OUT=ROOT/'results/benchmark-scoreboard'
NAMES={'v1.1':'NAVTEST PDMS','v2.2':'NAVTEST single-stage ePDMS','hard':'NavHard two-stage ePDMS'}
PRIMARY={'v1.1':93.,'v2.2':90.7,'hard':45.}
FALLBACK={'v1.1':92.3,'v2.2':90.1,'hard':None}


def main():
    out={};sources={}
    def add(family,name,information,metric,x,path,notes=''):
        if not 0<=x<=1:raise ValueError('Expected fractional native score')
        k=(family,name,information);row=out.setdefault(k,{'family':family,'policy':name,'information':information,'note':notes,'scores':{},'evidence':{}})
        if metric in row['scores'] and row['scores'][metric]!=100*x:raise ValueError('Conflicting released scores')
        row['scores'][metric]=100*x;row['evidence'][metric]=str(path.relative_to(ROOT));sources[str(path.relative_to(ROOT))]=sha(path)
    one=ROOT/'results/official-first-release-v1'
    for split,version,m in [('TEST','v1.1','v1.1'),('TEST','v2.2','v2.2'),('NAVHARD','v2.2','hard')]:
        p=one/(split+'-'+version+'.json');s=read(p)
        for n,ms in s['per_policy'].items():add('first frozen release',n,'current VLA observation and original public calibration',m,ms['score'],p)
        add('published reference','ReCogDrive IL five fixed noise streams','published baseline',m,s['group_scores']['published-IL'],p)
    for split in ('TEST','NAVHARD'):
        p=ROOT/'evidence/credit_inertia'/('opened-'+split+'.json')
        if p.exists():
            d=read(p);metrics=d['primary_policy_minus_beta0']
            for version,native in [('v1.1','PDMS'),('v2.2','ePDMS')] if split=='TEST' else [('hard','two_stage_ePDMS')]:
                base=metrics['online-memory'][native]['beta0']
                add('fixed inertial reranking','base','four raw sensor snapshots',version,base,p)
                for k,r in metrics.items():
                    info='persistent branch-local decision memory' if k=='online-memory' else 'four raw sensor snapshots'
                    add('fixed inertial reranking',k,info,version,r[native]['absolute'],p,'World4Scorer-style fixed history penalty')
        p=ROOT/'evidence/agentinput-inertia-v1'/('opened-'+split+'.json')
        if p.exists():
            verified=read(p)
            if verified['status']!='PASS' or verified['protocol']!='official AgentInput':
                raise ValueError('Unverified official request scores')
            for version,measures in verified['native'].items():
                if version not in ('v1.1','v2.2'):continue
                metric=version if split=='TEST' else 'hard'
                rec=measures['score']
                for arm,source in [('base','IL'),('previous VLA, beta .005','arm')]:
                    add('official request reproduction',arm,'official AgentInput, independent request',metric,rec[source],p)
        for scale in ('20k','full'):
            p=ROOT/f'results/cotrain-formal-{scale}-v1'/split/'summary.json'
            if not p.exists():continue
            d=read(p)
            for v,vv in d['version_results'].items():
                for n,x in vv['per_policy'].items():
                    add('independent dictionary '+scale,n,'single observation',v if split=='TEST' else 'hard',x['score'],p)
        root=ROOT/'results/policy-credit-real-v1'/split
        if (root/'summary.json').is_file():
            p=root/'summary.json';d=read(p)
            # The regular source report publishes family means. Fuse only rows exportable as a single policy.
            for v,k in d['scores'].items():
                for n,x in k['policy_family_means'].items():
                    if n=='base' or n.endswith('-ensemble'):add('native temporal credit',n,'single observation',v if split=='TEST' else 'hard',x,p)
        for study,info in [('credit-history-v1','four raw sensor snapshots'),('agentinput-credit-v1','official AgentInput, independent request'),
             ('spatial-synthetic-small-v1','single observation'),('spatial-synthetic-full-v1','single observation'),
             ('scale-native-small-v1','single observation'),('scale-native-full-v1','single observation'),
             ('metric-first-history-v1','official AgentInput, independent request'),
             ('geometric-history-v1','official AgentInput, independent request'),
             ('standalone-agent-v1','official AgentInput, independent request'),
             ('four-followup-v1/standard','official AgentInput, independent request'),
             ('four-followup-v1/raw','four raw sensor snapshots'),
             ('augmented-memory-small-v1','official AgentInput, independent request'),
             ('augmented-memory-full-v1','official AgentInput, independent request')]:
            p=ROOT/'results'/study/split/'summary.json'
            if not p.exists():continue
            d=read(p)
            for v,k in d['results'].items():
                for n,x in k['individual_scores'].items():
                    inputs='persistent branch-local decision memory' if n.startswith('online-') or n.endswith('-online') or '-online-' in n else info
                    add(study,n,inputs,v if split=='TEST' else 'hard',x,p)
        resume=ROOT/'evidence/resume-1204'
        path=resume/'cotrain-independent'/f'{split}.json'
        if path.exists():
            for ver,row in read(path)['results'].items():
                for name,measures in row['scores'].items():
                    info=('persistent branch-local decision memory' if '-online-' in name else
                          'official AgentInput, independent request' if '-history-vla-' in name or '-ctra-' in name else 'current VLA observation')
                    add('independent 1024-action heads',name,info,ver if split=='TEST' else 'hard',measures['score'],path)
        path=resume/'stream-agent'/split/'opened.json'
        if path.exists():
            for ver,row in read(path)['results'].items():
                add('streaming single-request API','spatial ensemble beta .04','persistent branch-local decision memory',
                    ver if split=='TEST' else 'hard',row['score'],path)
        if split=='NAVHARD':
            path=resume/'augmented-unknown/opened-NAVHARD.json'
            if path.exists():
                result=read(path)
                if (result['status'],result['groups'],result['observations'])!=('PASS',225,5912):
                    raise ValueError('Incomplete NavHard route-command reproduction')
                for name,arm in result['results'].items():
                    info=('persistent branch-local decision memory' if name.endswith('-online') else
                          'official AgentInput, independent request')
                    add('perturbation-trained head with four-way route text',name,info,'hard',
                        arm['contrast']['score']['arm'],path)
            path=resume/'augmented-api/full/opened.json'
            if path.exists():
                result=read(path)
                if (result['status'],result['requests'],result['groups'])!=('PASS',5912,225):
                    raise ValueError('Incomplete independent request deployment')
                add('stateless single-request API','perturbation-trained ensemble beta .005',
                    'official AgentInput, independent request','hard',result['score'],path)
        path=ROOT/'evidence/chainflow-85k/target-test-opened.json' if split=='TEST' else resume/'chainflow-unknown/target-navhard-opened.json'
        if path.exists():
            for ver,row in read(path)['results'].items():
                add('published reference','ChainFlow-VLA 85k','published baseline',ver if split=='TEST' else 'hard',
                    row['public_minus_control']['base']['score']['chainflow'],path)
        if split=='TEST':
            for ver in ('v1.1','v2.2'):
                path=resume/'native-audit/world4scorer-opened'/f'opened-{ver}.json'
                if path.exists():
                    pairs=read(path)['paired']
                    for arm in ('base','online','window-1','window-2','window-3'):
                        sc=pairs['online_minus_base']['score']['IL'] if arm=='base' else pairs[arm+'_minus_base']['score']['arm']
                        add('published reference','World4Scorer '+arm,'public camera planner',ver,sc,path)
    for r in out.values():
        r['preferred']=[NAMES[k] for k,x in r['scores'].items() if x>=PRIMARY[k]]
        r['fallback_numerical']=[NAMES[k] for k,x in r['scores'].items() if FALLBACK[k] is not None and x>=FALLBACK[k]]
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'navsim.csv';tmp=p.with_suffix('.pending')
    columns=['family','policy','information',*NAMES.values(),'preferred','fallback_numerical','note']
    with tmp.open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=columns);w.writeheader()
        for r in sorted(out.values(),key=lambda r:(r['family'],r['policy'])):
            w.writerow({**{k:r[k] for k in ('family','policy','information','note')},**{NAMES[k]:f'{x:.5f}' for k,x in r['scores'].items()},
                'preferred':' | '.join(r['preferred']),'fallback_numerical':' | '.join(r['fallback_numerical'])})
    tmp.replace(p)
    atomic_json(OUT/'navsim.json',{'updated_utc':datetime.now(timezone.utc).isoformat(),'status':'PASS','metrics':NAMES,'preferred_thresholds':PRIMARY,
               'fallback_thresholds':FALLBACK,'source_hashes':sources,'records':list(out.values()),'csv_sha256':sha(p),
               'interpretation':'Thresholds specified by owner. Input-protocol eligibility and new-method contribution are assessed separately. Fallback conditional on no preferred metric in the eligible set. HUGSIM and AlpaSim have independent sealed releases.'})
    print(len(out),len(sources),[(r['policy'],r['preferred']) for r in out.values() if r['preferred']],flush=True)


if __name__=='__main__':main()
