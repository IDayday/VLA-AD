"""Combine certified real-valued readouts with independent physical-cell bounds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from features_pack import sha
from kinematic_cell_verify import CONTRACT, ROOT, LD, physical_system, read, selected, stream
from qwen_isolated_final import staged, store


EPS=(1e-5,.001,.01)


def compatible_outer(witness, speed):
    area=witness['phi_interval']
    lo=np.asarray(area['lower'],dtype=LD);hi=np.asarray(area['upper'],dtype=LD)
    if lo.shape!=(32,) or hi.shape!=(32,) or np.any(lo>hi) or not np.isfinite([lo,hi]).all():
        raise ValueError('Invalid archived interval for a real-valued forward')
    matrix,rhs=physical_system(speed)
    positive_negative=np.maximum(matrix*lo,matrix*hi)
    return bool(np.all(positive_negative.sum(axis=1)<=rhs))


def statistic(values, recording):
    values=np.asarray(values,dtype=int)
    categories,inv=np.unique(recording,return_inverse=True)
    size=np.bincount(inv);counts=np.bincount(inv,weights=values)
    rng=np.random.default_rng(270947)
    samples=rng.multinomial(len(categories),np.ones(len(categories))/len(categories),size=5000)
    rates=(samples@counts)/(samples@size)
    return {'count':int(values.sum()),'denominator':len(values),'fraction':float(values.mean()),
            'recordings_with_positive':int((counts>0).sum()),'ci95':np.quantile(rates,[.025,.975]).tolist()}


def main(panel,groups):
    jobs,_=selected(panel,0,1)
    by_id={j['row']:j for j in jobs}
    high=ROOT/'upper'/f'panel-{panel}'
    signed=read(high/'complete.json'); upper_file=high/'verified.jsonl.gz'
    if (signed['contract_sha256']!=sha(CONTRACT) or signed['verified_sha256']!=sha(upper_file)
            or signed['status']!='COMPLETE_KINEMATIC_REAL_UPPER_PANEL' or signed['panel']!=panel or signed['rows']!=panel
            or signed['expanded_box_ulps']!=8):
        raise ValueError('Unbound interval-arithmetic upper witnesses')
    upper={r['row']:r for r in stream(upper_file)}
    if upper.keys()!=by_id.keys():
        raise ValueError('Physical readout population is incomplete')
    archive={};lower={};proofs={}
    for i in range(groups):
        folder=ROOT/'lower'/f'panel-{panel}'/f'group-{i:02d}'
        receipt=read(folder/'independent.json')
        if (receipt['status']!='LOWER_BOUNDS_INDEPENDENTLY_REPLAYED' or receipt['solve_sha256']!=sha(folder/'solve.json')
                or receipt['verifier_sha256']!=sha(Path(__file__).with_name('kinematic_cell_verify.py'))):
            raise ValueError('Unbound independently replayed lower witnesses')
        proofs[str(i)]=sha(folder/'independent.json')
        for r in receipt['rows']:
            k=(r['row'],r['protocol'])
            if k in lower:
                raise ValueError('Repeated lower-certificate identity')
            lower[k]=r
    if len(lower)!=2*panel:
        raise ValueError('Incomplete lower-bound cohort')
    table=defaultdict(dict); details=[]
    for version in ('v1','v2'):
        cases=[]
        for row,job in by_id.items():
            upperrow=upper[row]; low=lower[row,version]
            if not all(j['token']==job['token'] and j['session']==job['session'] and j['pair_id']==job['pair_id'] for j in (upperrow,low)):
                raise ValueError('Joined different real driving observations')
            u=upperrow['protocols'][version]
            ok=bool(upperrow['rank_certificate']['proved'] and u['Ureal'] is not None and not u['per_scene_geometry_positive_veto'])
            if ok:
                witness=u['U_witness']
                ok=bool(witness['inside_expanded_8ulp_box'] and compatible_outer(witness,low['initial_speed_mps'])
                        and u['Ureal']>=witness['loss_interval'][1])
            reach=bool(u['R'] and ok and u['R_witness'] is not None)
            if reach:
                reach=bool(u['R_witness']['inside_expanded_8ulp_box'] and compatible_outer(u['R_witness'],low['initial_speed_mps']))
            if reach and low['all_high_cells_empty']:
                raise ValueError('A physical high-cell witness contradicts an asserted exclusion of every high cell')
            flags={}
            for eps in EPS:
                target=u['Ureal']+eps if ok else float('inf')
                wide=bool(reach and low['wide_lower']>target)
                tight=bool(reach and low['tight_lower'] is not None and low['tight_lower']>target)
                without=bool(reach and low['tight_with_prior_for_empty_cells']>target)
                if wide and not tight:
                    raise ValueError('Adding valid geometry lost a signed certificate')
                flags[str(eps)]={'reachable':reach,'wide_and_reachable':wide,'physical_and_reachable':tight,
                        'new':tight and not wide,'new_requiring_empty_cell_cert':tight and not wide and not without,
                        'new_via_finite_loss_bound_alone':tight and not wide and without,'missing_valid_witness':not ok}
            cases.append((job['session'],flags))
            details.append({'row':row,'token':job['token'],'protocol':version,'upper':u['Ureal'],
                            'tight_lower':low['tight_lower'],'wide_lower':low['wide_lower'],
                            'empty_high_cells':low['empty_high_cells'],'flags':flags})
        for eps in EPS:
            es=str(eps)
            table[version][es]={field:statistic([f[es][field] for _,f in cases],[s for s,_ in cases])
                                for field in cases[0][1][es]}
    new_counts={v:table[v]['0.001']['new']['count'] for v in table}
    gate={'required':20,'epsilon':.001,'counts':new_counts,'passed':max(new_counts.values())>=20 if panel==512 else None}
    dest=ROOT/f'panel-{panel}-result'
    with staged(dest) as tmp:
        store(tmp/'rows.json',details)
        store(tmp/'complete.json',{'status':'COMPLETE_INDEPENDENT_KINEMATIC_CELL_COMPARISON','split':'TRAIN',
            'panel':panel,'groups':groups,'upper_sha256':sha(high/'complete.json'),'lower_receipts':proofs,
            'contracts_sha256':sha(CONTRACT),'rows_sha256':sha(tmp/'rows.json'),'source_sha256':sha(Path(__file__)),
            'protocols':dict(table),'expansion_gate':gate})
    print(panel,gate,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=int,required=True,choices=(4,512,2048))
    p.add_argument('--groups',type=int,default=1)
    args=p.parse_args()
    main(args.panel,args.groups)
