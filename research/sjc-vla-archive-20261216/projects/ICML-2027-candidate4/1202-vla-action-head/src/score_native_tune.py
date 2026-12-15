"""Re-evaluate the public IL reference on this paper's complete TUNE cohort."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import json

output=Path('results/native-il-tune')
def evaluate(proto):
    with (output/f'{proto}.log').open('w') as log:
        subprocess.run(['bash','src/score_policies.sh','--protocol',proto,'--split','TUNE','--predictions','native-il=runtime/features_native_il_tune/features_predictions.json','--output',str(output/proto),'--workers','28'],stdout=log,stderr=subprocess.STDOUT,check=True)
    j=json.loads((output/proto/'complete.json').read_text());return proto,j['models']['native-il']

if __name__=='__main__':
    output.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(2) as ex:d=dict(ex.map(evaluate,['v1','v2']))
    (output/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
