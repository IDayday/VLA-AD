"""Build two image comparisons, one committed formal episode per shard."""
from common import *
from review_examples import preview
base=ROOT/'dlc-run/early-bulk'
cases={r['sample_id']:r for r in read(base/'labels.json')}
plan=read(base/'plan.json')
dest=base/'manual';dest.mkdir(exist_ok=True)
items=[]
for node in plan['nodes']:
    ep=next(lines(node['manifest']))
    items.append(preview(cases[ep['sample_id']],base/'collected',dest))
save_json(dest/'items.json',items)
print([i['montage'] for i in items])

