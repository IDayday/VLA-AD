"""Same native reference; private compiler caches for each actual single GPU."""
from pathlib import Path
import sys,argparse
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
import native_reference_performance_v2 as original
def worker(a):
    sys.path[:0]=[str(R/'frozen/train_v1'),str(original.X/'frozen/performance_v1'),str(R/'code'),str(original.X/'code')]
    import b13_deployment as kernel
    setup=kernel.setup
    def isolated(label):setup(label+'/replica'+str(a.card))
    kernel.setup=isolated
    benchmark=kernel.benchmark
    def functional_gate(args):
        args.internal_score_tolerance=.01
        return benchmark(args)
    kernel.benchmark=functional_gate;original.worker(a)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','identity','launch']);p.add_argument('--selection',default=str(original.X/'resources/FINAL_MODEL_V3.json'));p.add_argument('--output',default=str(R/'deployment_native_reference_v3'));p.add_argument('--scope',default='DSW');p.add_argument('--card',type=int,default=0);a=p.parse_args();original.__file__=__file__
    if a.action=='worker':worker(a)
    else:getattr(original,a.action)(a)
