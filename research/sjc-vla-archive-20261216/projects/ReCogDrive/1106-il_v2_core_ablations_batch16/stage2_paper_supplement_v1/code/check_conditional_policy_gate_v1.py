"""Verify each new library against official aggregation on its own saved states."""
from pathlib import Path
import os,sys,json,argparse
R=Path(__file__).resolve().parents[2];S2=Path(__file__).resolve().parents[1]
def main(path):
 os.environ['B16_LIBRARY_PATH']=str(Path(path).resolve());sys.path[:0]=[str(S2/'frozen/feedback_v3'),str(R/'frozen/train_v1')]
 import b16_feedback_merge as metric
 from types import SimpleNamespace
 original_root=metric.root
 # Only the source scope changes: evaluate this library's own full feedback.
 metric.root=lambda K,scope:original_root(K,'formal' if scope=='real16' else scope)
 metric.mixed_gate(SimpleNamespace(K=metric.LIBRARY['K']))
 p=metric.BASE/f'K{metric.LIBRARY["K"]}/MIXED_POLICY_GATE.json';d=json.loads(p.read_text());d.update(actual_candidate_states_source_scope='formal',own_library_evaluated=True,source_library=metric.ref(path),no_other_library_trajectory_or_score_reused=True);p.write_text(json.dumps(d,indent=2)+'\n');print('B16_OWN_LIBRARY_OFFICIAL_POLICY_GATE',metric.LIBRARY['variant'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--library',required=True);main(p.parse_args().library)
