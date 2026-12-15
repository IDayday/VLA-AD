from common import *
from batch_edits import episodes,freeze,sha
from budget import register
p=ROOT/'demo'
rows=read(p/'selected.json')
assert len(rows)==1 and rows[0]['selected']['maneuver']['rejoined']
save_json(p/'scenes-for-training.json',rows)
manifest=p/'episodes.jsonl'
items=list(episodes(p))
assert len(items)==1 and len(items[0]['cameras'])==1
freeze(manifest,items)
save_json(p/'plan.json',dict(status='DSW_PILOT',steps=18,seed=1212,submitted=False,preflight=str(p),
    source_sha256=sha(p/'scenes-for-training.json'),episodes=1,cameras=1,nodes=[
        dict(manifest=str(manifest),run=str(p/'run'),sha256=sha(manifest))]))
register('phase3-i2-01','reserve',items,'核验施工区侧移、避让后回归及训练读取')
