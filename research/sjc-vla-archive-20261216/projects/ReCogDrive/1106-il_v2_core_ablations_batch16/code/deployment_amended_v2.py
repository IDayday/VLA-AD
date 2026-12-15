"""Historical K8 runtime factory isolated from training-time Bank monkeypatch."""
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
import deployment_amended_v1 as original
import argparse
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','launch','audit']);p.add_argument('--spec',required=True);p.add_argument('--card',type=int,default=0);p.add_argument('--scope',default='formal');a=p.parse_args()
 original.__file__=__file__
 if a.action=='worker':
  original.setup_paths();import deployment_internal_runtime_v2 as runtime
  sys.modules['deployment_internal_runtime_v1']=runtime
 original.__dict__[a.action](a)
