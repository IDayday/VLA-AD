"""Descriptive paired summaries on common scored scenes. Test outputs stay in evaluation."""
import argparse
import json
import collections
import statistics
import sys
sys.dont_write_bytecode=True
from aggregate import ROOT,OLD,read,check,write_atomic,manifests

def paired(left,right,tokens):
    def pair(key):
        valid=[t for t in tokens if left[t][key] is not None and right[t][key] is not None]
        if not valid:return dict(n=0)
        l=statistics.fmean(left[t][key] for t in valid)
        r=statistics.fmean(right[t][key] for t in valid)
        return dict(n=len(valid),reference=l,current=r,delta=r-l)
    return dict(n=len(tokens),metrics={key:pair(key) for key in ('driving_score','success','efficiency_pct','comfort')},
                new_successes=sum(not left[t]['success'] and right[t]['success'] for t in tokens),
                lost_successes=sum(left[t]['success'] and not right[t]['success'] for t in tokens),
                termination_transitions=dict(collections.Counter(left[t]['termination']+' -> '+right[t]['termination'] for t in tokens)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['refiner'])
    p.add_argument('--reference',choices=['legacy','il','rl'],default='rl')
    p.add_argument('--shards',type=int,default=8)
    p.add_argument('--reference-shards',type=int,default=8)
    a=p.parse_args()
    check(a.stage!=a.reference,'identical policy comparison')
    target=ROOT/'aggregate'/f'{a.stage}_{a.shards}'
    current=read(target/'progress.json')
    inventory=read(ROOT/'checks/inventory.json')
    if a.reference=='legacy':
        check(inventory['legacy_matches_archived_report'],'legacy audit needed')
        left={t:v['legacy'] for t,v in inventory['evidence'].items()}
        ref=OLD
    else:
        ref=ROOT/'aggregate'/f'{a.reference}_{a.reference_shards}'
        left=read(ref/'progress.json')['cells']
    right=current['cells']
    tokens=sorted(set(left)&set(right))
    check(tokens,'no shared scored cells')
    complete=tokens==manifests()
    out=dict(reference_path=str(ref),target_path=str(target),target_timestamp=current['timestamp'],
             state='full' if complete else 'partial_completion_order_biased',paired=paired(left,right,tokens))
    if complete:
        groups=collections.defaultdict(list)
        for t in tokens:
            for tag in inventory['evidence'][t]['taxonomy']:
                groups[tag].append(t)
                groups[tag[0]].append(t)
            groups['inserted' if right[t]['inserted'] else 'original'].append(t)
        out['groups']={k:paired(left,right,v) for k,v in sorted(groups.items())}
    write_atomic(target/f'paired_{a.reference}.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='groups'},indent=2))

if __name__=='__main__':main()
