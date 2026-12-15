"""Reconcile supplementary reviews with scored, same-noise text replays and the frozen cohort."""
from collections import Counter
from pathlib import Path
from statistics import mean
from base import WORK3, SEEDS, case, original, read, write
from summary import allowed_review_option, changes, select

RUN = WORK3/'followup'

def finalize():
    before = read(RUN/'before/acceptance.json')
    previous = {r['token']:r for r in before['rows']}
    history = read(WORK3/'history.json')
    initial_assignments = read(RUN/'assignments.json')
    object_assignments = read(RUN/'object-assignments.json')
    assigned = {g:items+object_assignments[g] for g,items in initial_assignments.items()}
    localized = {row['token'] for items in object_assignments.values() for row in items}
    tallies = Counter()
    rows = []
    for group, members in assigned.items():
        for member in members:
            t=member['token']
            old=previous[t]
            assert not old['accepted'] and not old['old'] and old['label'] in ('A1','A2')
            initial=read(Path(old['evidence']))
            revised=read(RUN/'reviews'/f'{t}.json')
            assert revised['token']==t and revised.get('evidence')
            proposal_dir=RUN/'proposals'/t
            job_dir=WORK3/'jobs'/t
            paths=sorted(proposal_dir.glob('*.json'))
            requests={int(p.parent.name) for p in job_dir.glob('*/request.json') if 26<=int(p.parent.name)<=32}
            assert requests=={int(p.stem) for p in paths},(t,requests,paths)
            assert len(paths)<=(2 if t in localized else 3) and old['new_attempts']+len(paths)<=9
            excluded = [str(x) for x in (initial.get('excluded') or [])]
            rejected_by_reviewer = [str(x) for x in (revised.get('excluded') or [])]
            scores=[]; valid=[]; audits={}
            for p in paths:
                n=int(p.stem); d=job_dir/f'{n:02d}'
                prop=read(p); req=read(d/'request.json')
                assert prop==req['proposal'] and req['token']==t
                decision=read(d/'decision.json')
                runs=read(d/'inference.json')['runs']
                for seed in SEEDS:
                    obs=runs[str(seed)]; base=original(case(t),seed)
                    assert obs['assistant_text']==req['text'] and obs['reasoning']==prop['text']
                    assert all(obs[k]==base[k] for k in ('expert_noise_sha256','processed_input_sha256','turn_ending_token_ids'))
                if decision['accepted']:
                    audit_file=RUN/'audit'/f'{t}-{n:02d}.json'
                    audit=read(audit_file)
                    assert Path(audit['path']).resolve()==d.resolve()
                    assert audit['corrected']==prop['text'] and audit['original']==decision['style']['original']
                    verdict=audit['verdict']
                    assert verdict in ('supported','exclude'),(t,n,verdict)
                    if verdict=='exclude' or str(n) in rejected_by_reviewer:excluded.append(str(n))
                    else:
                        opt={**decision,'path':str(d),'format':'v3'}
                        valid.append(opt);audits[str(d)]=audit
                scores.append({'path':str(d),'scores':[decision['scores'][str(s)]['score'] for s in SEEDS],
                               'mean':decision['mean'],'safe':decision['safe'],'numeric_pass':decision['accepted']})
            total=len(list(job_dir.glob('*/request.json')))
            assert total==old['new_attempts']+len(paths)
            chosen=min(valid,key=changes) if valid else None
            combined={**initial,'token':t,'previous_review':old['evidence'],'supplement_review':str(RUN/'reviews'/f'{t}.json'),
                      'evidence':revised['evidence'],'excluded':sorted(set(excluded+rejected_by_reviewer)),
                      'stop_reason': revised.get('stop_reason') or ('已通过三种子及独立文字复核。' if chosen else '')}
            assert combined['stop_reason']
            selected,*_=select(t,combined,history)
            assert (selected['path'] if selected else None)==(chosen['path'] if chosen else None)
            if chosen:
                proof=audits[chosen['path']]
                path=WORK3/'audit'/('style-root' if int(group)<=4 else 'style')/f'{t}.json'
                # Every case in this supplement was previously unresolved, so it has no published style record.
                write(path,{**proof,'verdict':'supported','assessment':proof.get('assessment') or proof.get('evidence'),
                            'path':chosen['path'],'original':chosen['style']['original'],'corrected':chosen['style']['corrected']})
            write(RUN/'final'/f'{t}.json',combined)
            best=max([x['mean'] for x in scores if x['safe']]+[0])
            tallies['trials']+=len(paths)
            tallies['numeric_passes']+=sum(x['numeric_pass'] for x in scores)
            tallies['semantic_passes']+=len(valid)
            tallies['selected']+=bool(chosen)
            tallies['best_safe_improved']+=best>old['best_safe_mean']+1e-12
            tallies['tested_scenes']+=bool(scores)
            rows.append(dict(token=t,group=group,sample='object' if t in localized else 'first',stratum=member['stratum'],previous_best_safe_mean=old['best_safe_mean'],
                          prior_attempts=old['new_attempts'],new_attempts=len(paths),scores=scores,
                          chosen=chosen['path'] if chosen else None,evidence=combined['evidence'],stop_reason=combined['stop_reason']))
    assert len(rows)==len({r['token'] for r in rows})==64 and len(localized)==16
    report=dict(baseline_accepted=before['accepted'],target=sum(before['labels'][k] for k in ('A1','A2')),**tallies,rows=rows)
    report['samples']={}
    for sample in ('first','object'):
        sub=[r for r in rows if r['sample']==sample]
        report['samples'][sample]={'scenes':len(sub),'attempted_scenes':sum(bool(r['scores']) for r in sub),
                                   'new_texts':sum(r['new_attempts'] for r in sub),'passed_scenes':sum(bool(r['chosen']) for r in sub)}
    write(RUN/'summary.json',report)
    print(dict(tallies))
if __name__=='__main__':finalize()
