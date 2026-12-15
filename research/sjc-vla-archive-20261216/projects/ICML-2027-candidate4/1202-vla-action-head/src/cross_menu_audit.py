"""Replay cross-menu certificates; reveal native D rewards only after the full seal."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from math import comb
from pathlib import Path
from time import monotonic

import numpy as np

from cross_menu_data import (BLIND, CELLS, EPS, GEOM, LSCALE, MODES, TASK, box, combos,
        compare, constraints, e_input, finite_sites, guard, layout, legal, lock, own,
        prepare_one, read, save, sha)
from heldout_action import geometry, read_label_cells, slot_arrays, utc
from heldout_action_eval import recording_block, to_blocks

BOOT_SEED=270943
DRAWS=2000


def entries(path):
    import json
    with gzip.open(path,'rt') as f:
        yield from map(json.loads,f)


def replay_lower(xyz,rows,proof):
    take=proof.get('dual_rows',[])
    units=proof.get('dual_units',[])
    if (len(take)!=len(units) or len(set(take))!=len(take)
            or any(type(i) is not int or not 0<=i<len(rows) for i in take)
            or any(type(w) is not int or not 0<w<=LSCALE for w in units) or sum(units)>LSCALE):
        raise ValueError('Invalid nonnegative exactly normalized sparse support')
    if not take:
        return 0.
    phi=xyz.astype(np.longdouble)
    selected=rows[np.asarray(take)]
    a,b=phi[selected[:,0]],phi[selected[:,1]]
    s=a-b
    length=np.sqrt((s*s).sum(1))
    lam=np.asarray(units,dtype=np.longdouble)/LSCALE
    weight=lam/length
    h=(weight[:,None]*s).sum(0)
    m=((weight[:,None]*s)*(a+b)).sum()*.5
    lo,hi=box()
    lower=m-np.where(h>=0,hi,lo)@h-guard(xyz,len(take))
    return float(max(0.,lower))


def replay(row,stored,cell,finite_only):
    xyz,groups=prepare_one(row,cell)
    if (stored['row']!=int(row['rows']) or stored['pair_id']!=int(row['pair_id'])
            or stored['eid']!=row['eid'].tolist() or stored['did']!=row['did'].tolist()
            or stored['constant_E']!=bool(np.ptp(row['eq'])==0)):
        raise ValueError('Blind replay row identity mismatch')
    point=stored['point_choice']
    anchor=int(np.argmax(row['eq']))
    d=xyz[32:];z=xyz[anchor]
    ranked=np.square(d-z).sum(1)
    candidates=np.flatnonzero(ranked<=ranked.min()+2**-37*(1+ranked.max()))
    nearest=[int(j) for j in candidates if compare(xyz,z,32+j,np.arange(32,64))]
    if point!={'e_slot':anchor,'all_d_ties':nearest,'fixed_d':min(nearest)}:
        raise ValueError('Traditional predictor changed before revealing outcomes')
    summaries={}
    for mode in MODES:
        part=stored['modes'][mode]; constraints_groups=groups[mode]
        fixed=finite_sites(xyz,constraints_groups)
        if (part['finite']!=sorted(fixed)
                or part['finite_witness_sites']!={str(j):x['center_slot'] for j,x in fixed.items()}):
            raise ValueError('64-center finite subset did not replay')
        if finite_only:
            if part['continuous'] is not None:
                raise ValueError('Unexpected continuum profile in separate finite-only study')
            summaries[mode]={'finite':part['finite'],'opt_upper':None,'checked_feasible':None,'unknown':None}
            continue
        targets=part['continuous']
        if [q['decision'] for q in targets]!=list(range(32)):
            raise ValueError('Each D candidate requires its own compatibility status')
        all_plausible=set(combos(constraints_groups))
        reachable=[];unknown=[]
        excluded=0; dual_count=0
        for out in targets:
            j=out['decision']
            if out['status']=='feasible':
                witness=out['witness']
                if tuple(witness['choice']) not in all_plausible or not legal(xyz,witness['z'],constraints_groups,witness['choice'],j):
                    raise ValueError('Saved point fails exact closed comparator or original physical box')
                reachable.append(j)
            else:
                proof_list=out['combinations']
                labels=[tuple(x['choice']) for x in proof_list]
                if len(labels)!=len(all_plausible) or set(labels)!=all_plausible:
                    raise ValueError('Unavailable high-site combination cannot support excluding a query')
                verified=True
                for q in proof_list:
                    pairs=constraints(xyz,constraints_groups,q['choice'],j)
                    bound=replay_lower(xyz,pairs,q)
                    ref=q['best_checked_dual_lower']
                    if (abs(bound-ref)>3e-9 or q['status'] not in ('excluded','unresolved')
                            or q['status']=='excluded' and bound<EPS-3e-9):
                        raise ValueError('Raw-coordinate support does not verify the submitted certificate')
                    verified=verified and bound>EPS+3e-10
                    dual_count+=len(q.get('dual_rows',[]))>0
                if verified:
                    if out['status']!='excluded':
                        raise ValueError('Verified exhaustive exclusion disagrees with the claimed state')
                    excluded+=1
                else:
                    unknown.append(j)
        if not set(fixed).issubset(reachable) or excluded+len(unknown)+len(reachable)!=32:
            raise ValueError('Finite implication failure or missing D classifications')
        summaries[mode]={'finite':part['finite'],'opt_upper':sorted(reachable+unknown),
                         'checked_feasible':reachable,'unknown':unknown,'excluded':excluded,
                         'dual_supports_replayed':dual_count,'lp_calls':part['lp_calls'],
                         'high_witness_combinations':part['high_witness_combinations']}
    return {'row':stored['row'],'pair_id':stored['pair_id'],'did':stored['did'],
            'point_choice':point,'constant_E':stored['constant_E'],'modes':summaries}


def verify_shard(args):
    root=own(args.root)/f'shard{args.shard:03d}'
    setup=read(root/'layout.json')
    g,_,source,parts,slots=layout(args.shard,setup['shards'],setup['smoke_pairs'],setup['finite_only'])
    if setup['pairs']!=parts.tolist() or setup['rows']!=g['rows'][slots].tolist() or setup['lock_sha256']!=lock():
        raise ValueError('Unexpected frozen shard layout')
    start=monotonic()
    def cell_run(cell):
        f=root/f'{cell}.jsonl.gz'
        rec=root/f'{cell}.json'
        r=read(rec)
        if (r['cell']!=cell or r['scenes']!=len(slots) or r['status']!='E_ONLY_COMPATIBILITY_SEALED'
                or r['native_D_label_reads']!=0 or r['layout_sha256']!=sha(root/'layout.json')
                or r['solver_sha256']!=sha(TASK/'src/cross_menu_solve.py') or r['blind_data_sha256']!=sha(f)
                or r['cell_evidence_sha256']!=sha(source[cell][0])):
            raise ValueError('Sealed E-only witness deck changed')
        data=e_input(source[cell][0],cell,slots,g)
        out=[]
        for j,stored in enumerate(entries(f)):
            out.append(replay({k:v[j] for k,v in data.items()},stored,cell,setup['finite_only']))
        if len(out)!=len(slots):
            raise ValueError('Partial independent certificate replay')
        checked=root/f'{cell}-verified.json'
        save(checked,{'status':'REPLAYED_WITHOUT_LP_OR_D_LABELS','cell':cell,'rows':out,'blind_sha256':sha(f),
               'blind_receipt_sha256':sha(rec),'layout_sha256':sha(root/'layout.json'),
               'source_sha256':sha(Path(__file__))})
        return cell,sha(checked)
    with ThreadPoolExecutor(args.workers) as pool:
        cells=dict(pool.map(cell_run,CELLS))
    save(root/'verified.json',{'status':'SHARD_ALL_8_VERIFIED_BEFORE_D_REVEAL','cells':cells,
          'layout_sha256':sha(root/'layout.json'),'contract_lock_sha256':lock(),
          'wall_s':monotonic()-start})
    print(f'Independent raw-coordinate LP certificate replay passed for all 8 strata at {root}',flush=True)


def seal_shards(root, *, enforce_top=False):
    manifest=read(root/'shard000/layout.json')
    binds={}
    seen=set()
    for i in range(manifest['shards']):
        folder=root/f'shard{i:03d}'
        part=read(folder/'layout.json')
        vpath=folder/'verified.json'
        v=read(vpath)
        if (part['shard']!=i or part['shards']!=manifest['shards']
                or any(part[k]!=manifest[k] for k in ('smoke_pairs','finite_only','lock_sha256','split','old_blind_sha256','input_sha256'))
                or part['lock_sha256']!=lock() or part['split']!='TRAIN'
                or seen&set(part['rows']) or v['layout_sha256']!=sha(folder/'layout.json')
                or set(v['cells'])!=set(CELLS) or v['status']!='SHARD_ALL_8_VERIFIED_BEFORE_D_REVEAL'):
            raise ValueError('Cannot authorize any D scores with missing or incompatible shards')
        for c in CELLS:
            ver=folder/f'{c}-verified.json'
            r=read(ver)
            if (r['layout_sha256']!=v['layout_sha256'] or sha(ver)!=v['cells'][c]
                    or r['blind_sha256']!=sha(folder/f'{c}.jsonl.gz')
                    or r['blind_receipt_sha256']!=sha(folder/f'{c}.json')
                    or r['cell']!=c or r['source_sha256']!=sha(Path(__file__))
                    or [k['row'] for k in r['rows']]!=part['rows']
                    or r['status']!='REPLAYED_WITHOUT_LP_OR_D_LABELS'):
                raise ValueError('Sealed prediction, independent replay or exact roster changed')
        binds[folder.name]=sha(vpath)
        seen.update(part['rows'])
    req=2*manifest['smoke_pairs'] if manifest['smoke_pairs'] else 2048 if manifest['finite_only'] else 256
    if len(seen)!=req:
        raise ValueError('No partial sample can receive a D reveal')
    if enforce_top:
        r=read(root/'SEALED.json')
        if (r['status']!='ALL_8_ALL_SHARDS_VERIFIED_D_LABELS_STILL_BLIND' or r['verified_sha256']!=binds
                or r['rows']!=sorted(seen) or r['contract_sha256']!=lock()):
            raise ValueError('Complete top-level seal does not match exact prediction content')
    return manifest,binds,sorted(seen)


def calibration(q,n):
    if n==0:
        return [None,None,None]
    r=np.sort(q.max()-q); size=len(r); denom=comb(size,n)
    success=int((q>=q.max()-.05).sum())
    mass_best=np.asarray([comb(size-i-1,n-1) if size-i-1>=n-1 else 0 for i in range(size)],dtype=float)/denom
    mass_worst=mass_best[::-1]
    return [float(r@mass_best),float(r@mass_worst),comb(success,n)/denom if success>=n else 0.]


def evaluate_one(row,q):
    best=float(q.max())
    high=q>=best-.05
    def stat(slots):
        if not slots:
            return {'n':0,'min_regret':None,'max_regret':None,'all_near_optimal':False,
                    'contains_near_optimal':False,'uniform_size_matched':calibration(q,0)}
        ix=np.asarray(slots)
        r=best-q[ix]
        return {'n':len(ix),'min_regret':float(r.min()),'max_regret':float(r.max()),
                'all_near_optimal':bool(high[ix].all()),'contains_near_optimal':bool(high[ix].any()),
                'uniform_size_matched':calibration(q,len(ix))}
    result={}
    for mode,out in row['modes'].items():
        m={'finite':stat(out['finite'])}
        if out['opt_upper'] is not None:
            m.update(upper=stat(out['opt_upper']),lower=stat(out['checked_feasible']),unknown=len(out['unknown']),
                     excluded=out['excluded'],dual_supports_replayed=out['dual_supports_replayed'])
            l,u=m['lower'],m['upper']
            m['compatibility_regret_endpoints']={
                'best_regret_lower':u['min_regret'],'best_regret_upper':l['min_regret'],
                'worst_regret_lower':l['max_regret'],'worst_regret_upper':u['max_regret']}
        result[mode]=m
    return {**row,'D_native':q.tolist(),'D_constant':bool(np.ptp(q)==0),
            'point_ties':stat(row['point_choice']['all_d_ties']),
            'point':stat([row['point_choice']['fixed_d']]),'menus':result}


def summarize(rows,slotpath):
    session,codes,counts=recording_block(np.asarray([r['session'] for r in rows]))
    rr=[]
    for row in rows:
        p=row
        for k in slotpath:
            p=p[k]
        rr.append(p)
    boot=np.random.default_rng(BOOT_SEED).multinomial(len(session),np.ones(len(session))/len(session),size=DRAWS)
    def interval(values):
        x=np.asarray([v if v is not None else 0. for v in values])
        use=np.asarray([v is not None for v in values])
        if not np.any(use):
            return {'defined_rows':0,'mean':None,'recording_ci95':None}
        num=boot@to_blocks(x,codes,len(session))
        den=boot@to_blocks(use.astype(float),codes,len(session))
        y=num[den>0]/den[den>0]
        return {'defined_rows':int(use.sum()),'mean':float(x.sum()/use.sum()),'recording_ci95':np.quantile(y,[.025,.975]).tolist()}
    ret={k:interval([r[k] for r in rr]) for k in ('n','min_regret','max_regret','all_near_optimal','contains_near_optimal')}
    ret['size_matched_uniform']={key:interval([r['uniform_size_matched'][i] for r in rr])
                  for i,key in enumerate(('min_regret','max_regret','all_near_optimal'))}
    ret['empty']=interval([r['n']==0 for r in rr])
    ret['full_D']=interval([r['n']==32 for r in rr])
    ret['full_scenes']=len(rows)
    ret['recordings']=len(session)
    return ret


def reveal(root):
    manifest,proof,ids=seal_shards(root,enforce_top=True)
    _,grec,g=geometry(GEOM)
    all_idx=np.flatnonzero(np.isin(g['rows'],ids))
    saves={}
    result={}
    # Native array files, including the D cells, are first opened after this global proof is durable.
    save(root/'D-label-reveal-authorized.json',{'status':'ALL_BLIND_PROOFS_PRECEDE_NATIVE_D_SCORE_ACCESS',
         'sealed_sha256':sha(root/'SEALED.json'),'revealed_utc':utc(),'rows':len(ids)})
    for src in grec['labels_declared_identity'].values():
        if sha(Path(src['file']))!=src['sha256']:
            raise ValueError('Native TRAIN reward source changed')
    for cell in CELLS:
        ver=cell.split('-')[-1]
        _,d=slot_arrays(g,cell)
        q=read_label_cells(grec['labels_declared_identity'][ver],g['rows'][all_idx],d[all_idx])
        pred={}
        for name in proof:
            data=read(root/name/f'{cell}-verified.json')['rows']
            pred.update({z['row']:z for z in data})
        deck=[]
        for i,j in enumerate(all_idx):
            r=pred[int(g['rows'][j])]
            if r['did']!=g['ids'][j,d[j]].tolist():
                raise ValueError('Blind action order mismatches native label lookup')
            out=evaluate_one(r,q[i])
            deck.append({**out,'session':str(g['sessions'][j])})
        saves[cell]=deck
        save(root/f'{cell}-scored.json',deck)
    groupings={**{k:[k] for k in CELLS}}
    for cond in ('random_id','geometry_block'):
        for ver in ('v1','v2'):
            groupings[f'{cond}-crossfit-{ver}']=[f'{cond}-fold{i}-{ver}' for i in (0,1)]
    for group,keys in groupings.items():
        rows=[z for key in keys for z in saves[key]]
        by={}
        for mode in MODES:
            choices=['finite'] if manifest['finite_only'] else ['finite','lower','upper']
            by[mode]={label:summarize(rows,('menus',mode,label)) for label in choices}
            if not manifest['finite_only']:
                by[mode]['unresolved_candidates_total']=sum(r['menus'][mode]['unknown'] for r in rows)
                by[mode]['scenes_with_any_unresolved']=sum(r['menus'][mode]['unknown']>0 for r in rows)
                by[mode]['fully_certified_nonempty_and_all_near_optimal']=sum(r['menus'][mode]['lower']['n']>0 and
                           r['menus'][mode]['upper']['all_near_optimal'] for r in rows)
        result[group]={'n_scene_folds':len(rows),'n_unique_scenes':len({r['row'] for r in rows}),
           'constant_E':sum(r['constant_E'] for r in rows),'constant_D':sum(r['D_constant'] for r in rows),
           'point':summarize(rows,('point',)),'point_ties':summarize(rows,('point_ties',)),'definitions':by}
    full_keys=[k for k in groupings if '-crossfit-' in k]
    proceed=None if manifest['finite_only'] or manifest['smoke_pairs'] else not all(
        result[k]['definitions'][m]['lower']['full_D']['mean']>=.95 for m in MODES for k in full_keys)
    save(root/'summary.json',{'status':'CROSS_MENU_NATIVE_D_EVALUATION_COMPLETE','split':'TRAIN','scenes':len(ids),
          'finite_only':manifest['finite_only'],'cross_scene_recording_bootstrap':DRAWS,
          'bootstrap_seed':BOOT_SEED,'geometry_lock_sha256':lock(),'seal_sha256':sha(root/'SEALED.json'),
          'continue_wide_box_not_trivial_by_full_D_rule':proceed,'reported':result})
    print(f'Native D scores revealed only after a full seal, {len(ids)} TRAIN scenes',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    a=p.add_subparsers(dest='command',required=True)
    for name in ('verify','seal','reveal'):
        q=a.add_parser(name)
        q.add_argument('--root',type=Path,required=True)
        if name=='verify':
            q.add_argument('--shard',type=int,required=True)
            q.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    root=own(args.root)
    if args.command=='verify':
        verify_shard(args)
    elif args.command=='seal':
        _,bind,rows=seal_shards(root)
        save(root/'SEALED.json',{'status':'ALL_8_ALL_SHARDS_VERIFIED_D_LABELS_STILL_BLIND',
             'verified_sha256':bind,'rows':rows,'contract_sha256':lock(),'sealed_utc':utc()})
    else:
        reveal(root)


if __name__=='__main__':
    main()
