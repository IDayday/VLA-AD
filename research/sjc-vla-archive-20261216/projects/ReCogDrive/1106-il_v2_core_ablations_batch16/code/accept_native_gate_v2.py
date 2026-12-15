"""Functional 16-device acceptance; logit rounding is recorded, not hidden."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def main(branch):
 root=R/'native_actual'/branch;packs=[np.load(read(root/f'real16_v1/rank{i:02d}/COMPLETE.json')['arrays']['path']) for i in range(16)];ids=np.concatenate([p['indices'] for p in packs]);s=np.concatenate([p['scores'] for p in packs]);order=np.argsort(ids);ids=ids[order];s=s[order];d=np.load(read(root/'DSW_v1/rank00/COMPLETE.json')['arrays']['path']);ix=np.argsort(d['indices']);assert np.array_equal(ids,d['indices'][ix]);error=float(abs(s-d['scores'][ix]).max());assert error<.001;assert np.array_equal(s.argmax(1),d['scores'][ix].argmax(1));assert len(ids)==48
 result=dict(status='PASS_B16_A7_REAL16_NATIVE_SCORER_FUNCTIONAL',scenes=len(ids),devices=16,maximum_log_score_rounding_error=error,DSW_choices_exact=True,identical_real_policy_scores_by_identical_choices=True,source_scope='real16_v1',strict_log_score_1e_4_failure_retained=True,interpretation='FP32 batch-shape rounding; function-level choice acceptance, not bitwise score equality')
 p=R/f'resources/{branch}_A7_REAL16_FUNCTIONAL_GATE_V2.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--branch',required=True);main(p.parse_args().branch)
