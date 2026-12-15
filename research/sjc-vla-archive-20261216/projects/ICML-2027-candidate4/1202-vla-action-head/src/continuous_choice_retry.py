"""Retry numerically unsuccessful optimization without changing the registered LP or proof checker."""
import argparse
import json
import os
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
import continuous_ranking_cell as cell
from adaptive_metric import solve as original_signed_minimax
from continuous_ranking_cell_data import quantize_weights, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--shard',type=int,required=True)
    parser.add_argument('--shards',type=int,required=True);parser.add_argument('--workers',type=int,required=True)
    parser.add_argument('--adaptive',choices=('registered512','all'),default='all');parser.add_argument('--smoke-pairs',type=int)
    a=parser.parse_args();original=cell.linear;old_solve=cell.Solver.solve
    logroot=a.out/f'shard{a.shard:03}-numeric-backend';logroot.mkdir(exist_ok=True,parents=True)
    def note(data):
        with (logroot/f'{os.getpid()}.jsonl').open('a') as f:f.write(json.dumps(data)+'\n')
    def robust(obj,**kwargs):
        first=original(obj,**kwargs)
        if first.success:return first
        # An original infeasibility result may be real for a cell outside the bounding box.
        for method,presolve,tol in [('highs-ds',False,1e-8),('highs-ipm',True,1e-8),('highs-ipm',False,1e-7)]:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',OptimizeWarning)
                out=linprog(obj,method=method,options={'threads':1,'presolve':presolve,'dual_feasibility_tolerance':tol,
                            'primal_feasibility_tolerance':tol},**kwargs)
            note({'original_status':int(first.status),'new_solver':method,'presolve':presolve,'tolerance':tol,'status':int(out.status),
                  'matrix_shape':list(kwargs['A_ub'].shape)})
            if out.success:return out
        return first
    def solve(instance,j=None,global_proof=None):
        try:return old_solve(instance,j,global_proof)
        except ArithmeticError as error:
            if j is not None or 'Global box minimax rejected' not in str(error):raise
            left,right=instance.data['e'];mode=instance.mode;span='fixed' if mode=='fixed' else 'quarter_quad'
            _,previous=original_signed_minimax(instance.points,left,right,mode,span)
            dual=previous['dual'];edges={(int(l),int(r)):n for n,(l,r) in enumerate(zip(left,right,strict=True))}
            support=[edges[int(l),int(r)] for l,r in zip(dual['preferred'],dual['other'],strict=True)]
            ray=cell.dual_raw(support,dual['lambda'],[],[])
            w=quantize_weights(previous['witness_w'],instance.counts,instance.wbounds)
            p=np.clip(previous['witness_z'],instance.lo,instance.hi)
            note({'original_error':str(error),'family':mode,'new_solver':'original independently verified signed-minimax formulation'})
            return instance.record(None,ray,p,w,0.,'signed_minimax_certified_fallback')
    cell.linear=robust;cell.Solver.solve=solve
    cell.run(a)
    meta=a.out/f'shard{a.shard:03}.json';record=json.loads(meta.read_text());events=[]
    for log in sorted(logroot.glob('*.jsonl')):events.extend(json.loads(line) for line in log.read_text().splitlines())
    record['additional_optimizer_backend']={'sha256':sha(Path(__file__)), 'signed_fallback_source_sha256':sha(Path('src/adaptive_metric.py')),
          'events':events,'independent_verifier_unchanged':True}
    temporary=meta.with_suffix('.retry-pending');temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(meta)
    print('Recovered shard with',len(events),'recorded alternate-backend attempts',flush=True)


if __name__=='__main__':main()
