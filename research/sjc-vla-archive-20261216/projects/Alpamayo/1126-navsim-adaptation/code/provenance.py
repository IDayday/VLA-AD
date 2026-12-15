"""Hash the input contracts and executable components used in this comparison."""
from hashlib import sha256
from pathlib import Path
import json
from cohorts import TASK
project=TASK.parent
base=project/'1121-first-baselines'
files=[*sorted((TASK/'code').glob('*.py')),*sorted((TASK/'code').glob('*.sh')),TASK/'run_policy.sh',TASK/'code/cfg_model.patch',
       *[base/'code/navsim_r2'/f for f in ['contract.py','infer.py','score.py','aggregate.py']],base/'code/hugsim/actor.py',
       *[base/'config'/m/'driver-config.yaml' for m in ('1.5','edge')],
       *[project/'public/envs/alpamayo-drivers-ppu22/lib/python3.12/site-packages/alpasim_driver/models'/f for f in ['alpamayo1_5_model.py','alpamayo2_edge_model.py','alpamayo_base.py']],
       base/'work/navsim/summary/summary.json',TASK/'work/navigation/alpamayo1_5.py',
       *[project/'public/models'/name/'config.json' for name in ['Alpamayo-1.5-10B','Alpamayo2-Edge']],
       *[p for p in (TASK/'work').glob('*.json') if p.stem in ['dev','holdout','smoke']],
       TASK/'work/frequency/dev.json',TASK/'work/route/smoke.json']
data={str(p.relative_to(project)):sha256(p.read_bytes()).hexdigest() for p in files}
(TASK/'work/provenance.json').write_text(json.dumps(data,indent=2))
