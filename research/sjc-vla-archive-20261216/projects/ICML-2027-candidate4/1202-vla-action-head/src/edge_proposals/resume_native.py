"""Resume an immutable native phase if its accepted output has yet to appear."""
import argparse
from campaign import EVAL, emit, report, score

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('role',choices=['design','confirm']);p.add_argument('phase',choices=['v1','v2','emit','report']);p.add_argument('--workers',type=int,default=31);a=p.parse_args()
    root=EVAL/a.role
    if a.phase in ('v1','v2'):
        score(a.role,a.phase,a.workers)
    elif a.phase=='emit' and not (root/'commands.json').exists():
        emit(a.role)
    elif a.phase=='report' and (not (root/'summary.json').exists() or a.role=='design' and not (EVAL/'selection.json').exists()):
        report(a.role)
