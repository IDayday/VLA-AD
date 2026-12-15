"""Select unique nCoC episodes and reserve spare candidates for failed renders."""

import argparse
from bisect import bisect_left, bisect_right, insort
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from event_motion import shows_approach
from geometry import save_json
from prepare_inputs import REFERENCE_FILES, TASK, resolve_staged_id
from source_spacing import BACKFILL_GAP_US, CROSS_CATEGORY_GAP_US, SAME_CATEGORY_GAP_US, case_spacing
from templates import EVENT_REVISIONS


def assign_appearance(row):
    if row['event']['kind']!='R-3' or not REFERENCE_FILES['coco_robot'][0].is_file():
        return row
    if len(row['actors'])!=1 or row['actors'][0]['ref']!='robot':
        return row
    marker=sha256(row['token'].encode()).digest()[0]
    if marker>=64:
        return row
    native_id=row['sample_id']
    return dict(row,sample_id=f'{native_id}coco',native_scored_sample_id=native_id,
                actors=[dict(row['actors'][0],ref='coco_robot')])


def spaced_capacity(rows):
    last={}
    count=0
    for row in sorted(rows,key=lambda item:item['t0_us']):
        session=row['session']
        timestamp=row['t0_us']
        if session not in last or timestamp-last[session]>=SAME_CATEGORY_GAP_US:
            last[session]=timestamp
            count+=1
    return count


def compare_capacity(candidates, categories, count, keep, cross_gap=CROSS_CATEGORY_GAP_US):
    # Give the rare categories first choice of episodes. The published manifest
    # is reordered by the original NAVSAFE ranking before inference starts.
    held={}; chosen=defaultdict(list); city=defaultdict(Counter); times=defaultdict(list)
    category_times=defaultdict(list)

    def too_near(row,category,spacing):
        timestamp=row['t0_us']; session=row['session']
        return (any(abs(timestamp-t)<spacing for t in times[session]) or
                any(abs(timestamp-t)<SAME_CATEGORY_GAP_US for t in category_times[session,category]))

    def reserve(row,category):
        held[row['token']]=category
        insort(times[row['session']],row['t0_us'])
        insort(category_times[row['session'],category],row['t0_us'])
        chosen[category].append(row)
        city[category][row['map']]+=1

    for row in keep:
        category=row['event']['kind']
        if category not in categories or row['token'] in held or len(chosen[category])>=count:
            raise ValueError(f'Cannot retain conflicting accepted sample: {row["sample_id"]}')
        reserve(row,category)
    case_spacing(keep)
    available={category:spaced_capacity(rows) for category,rows in candidates.items()}
    order=sorted(categories,key=lambda category:available[category])
    starts=defaultdict(lambda: defaultdict(list))
    for category, rows in candidates.items():
        for row in rows:
            starts[row['session']][category].append(row['t0_us'])
    for by_category in starts.values():
        for timestamp_list in by_category.values():
            timestamp_list.sort()

    pressure={}
    for index, category in enumerate(order):
        later=set(order[index+1:])

        def conflicts(row):
            timestamp=row['t0_us']
            return sum(
                (bisect_left(series,timestamp+SAME_CATEGORY_GAP_US)-bisect_right(series,timestamp-SAME_CATEGORY_GAP_US))
                / len(candidates[code])
                for code,series in starts[row['session']].items() if code in later
            )

        pressure[category]={row['token']:conflicts(row) for row in candidates[category]}

    def fill(category,spacing):
        if len(chosen[category])>=count:
            return
        pools=defaultdict(list)
        for row in candidates[category]:
            pools[row['map']].append(row)
        for rows in pools.values():
            rows.sort(key=lambda row:(pressure[category][row['token']],
                                      -row['selected']['native_metrics']['pdm_score'],row['token']))
        while len(chosen[category])<count and any(pools.values()):
            place=min((label for label,pool in pools.items() if pool),key=lambda label:(city[category][label],label))
            row=pools[place].pop(0)
            if row['token'] not in held and not too_near(row,category,spacing):
                reserve(dict(row,allocation_spacing_us=spacing),category)

    for category in order:
        fill(category,13_400_000)
        fill(category,SAME_CATEGORY_GAP_US)
    for category in order:
        fill(category,CROSS_CATEGORY_GAP_US)
    if cross_gap==BACKFILL_GAP_US:
        for category in order:
            fill(category,BACKFILL_GAP_US)
    return chosen,city


def exact_fill(candidates,categories,count,keep,greedy,allow_partial=False,
               cross_gap=CROSS_CATEGORY_GAP_US):
    """Look for all quotas, or maximize valid independent picks for a partial batch."""
    remaining={category:count for category in categories}
    reserved_tokens={row['token'] for row in keep}
    reserve_times=defaultdict(list)
    for row in keep:
        category=row['event']['kind']
        remaining[category]-=1
        reserve_times[row['session']].append((category,row['t0_us']))

    rows=[]; groups=defaultdict(list); sessions=defaultdict(list); same_category=defaultdict(list)
    for category in categories:
        for row in candidates[category]:
            repeats=any(abs(row['t0_us']-t)<(SAME_CATEGORY_GAP_US if cat==category else cross_gap)
                        for cat,t in reserve_times[row['session']])
            if remaining[category] and row['token'] not in reserved_tokens and not repeats:
                i=len(rows); rows.append(row)
                groups[category].append(i)
                sessions[row['session']].append(i)
                same_category[row['session'],category].append(i)
        if not allow_partial and len(groups[category])<remaining[category]:
            return None

    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    matrix_row=[]; matrix_column=[]; lower=[]; upper=[]

    def add_constraint(indices,min_picks,max_picks):
        matrix_row.extend([len(lower)]*len(indices))
        matrix_column.extend(indices)
        lower.append(min_picks); upper.append(max_picks)

    def add_time_constraints(time_groups,spacing):
        for group in time_groups.values():
            group.sort(key=lambda i:rows[i]['t0_us'])
            times=[rows[i]['t0_us'] for i in group]
            previous=-1
            for start,timestamp in enumerate(times):
                end=bisect_left(times,timestamp+spacing,start+1)
                if end>start+1 and end>previous:
                    add_constraint(group[start:end],0,1)
                    previous=end

    for category in categories:
        if groups[category]:
            add_constraint(groups[category],0 if allow_partial else remaining[category],remaining[category])
    add_time_constraints(sessions,cross_gap)
    add_time_constraints(same_category,SAME_CATEGORY_GAP_US)
    size=len(rows)
    if not size:
        return None
    matrix=coo_matrix((np.ones(len(matrix_row)),(matrix_row,matrix_column)),shape=(len(upper),size)).tocsc()
    prior={(row['event']['kind'],row['token']):row for group in greedy.values() for row in group}
    rank={category:i for i,category in enumerate(categories)}
    if allow_partial:
        secondary=1/(sum(remaining.values())+1)
        reward=[1+secondary*(.6*(1-rank[row['event']['kind']]/len(rank))+
                            .3*((row['event']['kind'],row['token']) in prior)+
                            .1*row['selected']['native_metrics']['pdm_score']) for row in rows]
    else:
        reward=[float((row['event']['kind'],row['token']) in prior)+.1*row['selected']['native_metrics']['pdm_score']
                for row in rows]
    result=milp(-np.asarray(reward),integrality=np.ones(size),bounds=Bounds(0,1),
                constraints=LinearConstraint(matrix,lower,upper),options={'time_limit':120.})
    if result.x is None:
        return None
    picked=(result.x>.5).astype(int)
    actual=matrix@picked
    if np.any(actual<lower) or np.any(actual>upper) or np.sum(picked)+len(keep)<len(prior):
        return None
    selected=defaultdict(list); city=defaultdict(Counter)
    for row in [*keep,*(rows[i] for i in np.flatnonzero(picked))]:
        category=row['event']['kind']
        selected[category].append(prior.get((category,row['token']),
                                             dict(row,allocation_spacing_us=cross_gap)))
        city[category][row['map']]+=1
    return selected,city


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path,help='directory of native-score-accepted case JSON files by event code')
    parser.add_argument('output',type=Path)
    parser.add_argument('--add',type=Path,action='append',default=[])
    parser.add_argument('--per-class',type=int,default=300)
    parser.add_argument('--optimize-partial',action='store_true',
                        help='maximize the number of independent samples when some classes lack candidates')
    parser.add_argument('--strict-cross-spacing',action='store_true',
                        help='keep 4 seconds between all new cross-category decisions for a capacity comparison')
    parser.add_argument('--keep',type=Path,help='already approved case rows, retained during replacement')
    parser.add_argument('--rebalance',type=Path,help='allow exchanges in this prepared cohort, preserving each category count')
    parser.add_argument('--locked-index',type=Path,help='TRAIN.json with approved pilot IDs to preserve during exchanges')
    parser.add_argument('--reject',type=Path,help='one failed episode token per line, excluded during replacement')
    parser.add_argument('--visibility-audit',type=Path,action='append',default=[],
                        help='exclude camera layouts rejected by an earlier automated visibility pass')
    args=parser.parse_args()
    ranked=json.loads((TASK/'inputs/navsafe-ranking.json').read_text())['ranking']
    categories=[row['category'] for row in ranked if row['planned_samples']]
    inventory=json.loads((TASK/'records/source-inventory.json').read_text())
    forbidden=set().union(*map(set,inventory['forbidden_sessions'].values()))
    keep=json.loads(args.keep.read_text()) if args.keep else []
    if args.rebalance and (args.keep or args.strict_cross_spacing or not args.locked_index):
        parser.error('Use --rebalance with --locked-index, separately from --keep and --strict-cross-spacing')
    rejection_ledger=TASK/'records/rejected-source-tokens.txt'
    rejected=set(rejection_ledger.read_text().split()) if rejection_ledger.is_file() else set()
    if args.reject:
        rejected.update(args.reject.read_text().split())
    excluded=set()
    for audit in args.visibility_audit:
        for row in json.loads(audit.read_text())['failures']:
            excluded.add(row['sample_id'])
    def usable(row):
        return row['sample_id'] not in excluded and row.get('native_scored_sample_id') not in excluded
    if any(row['session'] in forbidden or row['token'] in rejected or not usable(row) or
           not row['selected'].get('native_metrics') for row in keep):
        raise ValueError('Retained cases must have independent sources and accepted native metrics')
    retimed_receipt=TASK/'records/c2-retimed-visual-acceptance.json'
    retimed_ready=retimed_receipt.is_file() and json.loads(retimed_receipt.read_text())['status']=='PASS'
    candidates={}
    for category in categories:
        found={}
        current_revision=EVENT_REVISIONS.get(category,1)
        for directory in [args.source,*args.add]:
            path=directory/f'{category}.json'
            if not path.exists():
                continue
            rows=json.loads(path.read_text())
            if any(row['session'] in forbidden or row['event']['kind']!=category for row in rows):
                raise ValueError(f'Category or source leakage in {path}')
            for row in rows:
                if (row['token'] not in rejected and usable(row) and row['event'].get('template_revision',1)==current_revision and
                        (retimed_ready or row['event']['road_feature']!='retimed_recorded_cross_traffic') and
                        shows_approach(category,row['actors']) and
                        row['selected'].get('native_metrics') and row['token'] not in found):
                    # Alternative trajectory proposals remain in each native receipt cohort.
                    found[row['token']]={key:value for key,value in row.items()
                                         if key not in ('candidates','candidate_poses')}
        candidates[category]=list(found.values())
    proof=None
    if args.rebalance:
        from rebalance import rebalance
        # A visual rejection removes the source across all categories. A failed
        # projection only removes that layout. Locked pilot IDs are still required.
        keep=[row for row in json.loads(args.rebalance.read_text())
              if usable(row) and row['token'] not in rejected]
        if any(r['session'] in forbidden or
               r['event']['kind'] not in categories or not r['selected'].get('native_metrics') for r in keep):
            raise ValueError('Ineligible existing row in exchange pool')
        locked={row[1] for row in json.loads(args.locked_index.read_text())}
        selected,city,proof=rebalance(candidates,categories,args.per_class,keep,locked)
        print('REBALANCED',proof,flush=True)
    else:
        selected,city=compare_capacity(candidates,categories,args.per_class,keep)
    if not args.rebalance and any(len(selected[category])<args.per_class for category in categories):
        exact=exact_fill(candidates,categories,args.per_class,keep,selected,allow_partial=args.optimize_partial)
        if exact is not None:
            selected,city=exact
    primary=[row for category in categories for row in selected[category]]
    if not args.rebalance and not args.strict_cross_spacing and any(len(selected[category])<args.per_class for category in categories):
        selected,city=compare_capacity(candidates,categories,args.per_class,primary,BACKFILL_GAP_US)
        if any(len(selected[category])<args.per_class for category in categories):
            exact=exact_fill(candidates,categories,args.per_class,primary,selected,
                             allow_partial=args.optimize_partial,cross_gap=BACKFILL_GAP_US)
            if exact is not None:
                selected,city=exact
    keep_tokens={(row['event']['kind'],row['token']) for row in keep}
    output=[row if (category,row['token']) in keep_tokens else resolve_staged_id(assign_appearance(row))
            for category in categories for row in selected[category]]
    if len({row['token'] for row in output})!=len(output):
        raise ValueError('Repeated decision in selected cohort')
    exceptions=case_spacing(output)
    save_json(args.output.with_suffix('.spacing.json'),exceptions)
    save_json(args.output,output)
    counts={category:len(selected[category]) for category in categories}
    status='PASS' if all(n==args.per_class for n in counts.values()) else 'PARTIAL'
    save_json(args.output.with_suffix('.summary.json'),dict(status=status,selected=len(output),by_category=counts,
              primary_samples=sum(r.get('allocation_spacing_us')!=BACKFILL_GAP_US for r in output),
              cross_category_backfill_samples=sum(r.get('allocation_spacing_us')==BACKFILL_GAP_US for r in output),
              rebalance=proof,
              pairs_under_4s=len(exceptions),
              candidate_counts={k:len(v) for k,v in candidates.items()},by_city=city,
              standalone_capacity={key:spaced_capacity(rows) for key,rows in candidates.items()},
              by_allocation_spacing_us=Counter(row.get('allocation_spacing_us',0) for row in output)))
    print(f'{status}: {counts}',flush=True)


if __name__=='__main__':
    main()
