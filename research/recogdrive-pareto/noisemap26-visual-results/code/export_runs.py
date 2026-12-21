"""Copy aggregate fit receipts only. Never publish checkpoints, inputs or identifiers."""
from pathlib import Path
import sys,json,hashlib,os
src=Path(os.environ['OUT'])
dst=Path(__file__).resolve().parents[1]
tier=sys.argv[1]
seeds,steps,file={'pilot':([19],2048,'inner-19.json'),'dense':([19],4096,'inner-19.json')}[tier]
summary=json.loads((src/tier/file).read_bytes())
assert summary['seeds']==seeds
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''): h.update(data)
    return h.hexdigest()
def store(path,data):
    if path.is_file():assert json.loads(path.read_bytes())==data
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
arms=['state','vlm','current','history','visual','sides']
records={}
for seed in seeds:
    for arm in arms:
        key=f'{arm}-{seed}'
        d=src/tier/key
        fit=json.loads((d/'fit.json').read_bytes())
        assert fit['step']==steps and fit['complete'] and len(fit['history'])==steps//512
        assert fit['best']['step']==max(fit['history'],key=lambda v:v['S'])['step']
        assert fit['meta']['arm']==arm and fit['meta']['cfg']['seed']==seed
        assert fit['meta']['visual']==summary['visual']
        best=sha(d/'best.pt')
        assert best==summary['locked'][key]
        records[key]={'time':json.loads((d/'timing.json').read_bytes()),'best':best,'last':sha(d/'last.pt')}
        store(dst/tier/key/'fit.json',fit)
store(dst/tier/file,summary)
store(dst/tier/'runs.json',records)
store(dst/tier/'camera.json',json.loads((src/tier/'camera.json').read_bytes()))
