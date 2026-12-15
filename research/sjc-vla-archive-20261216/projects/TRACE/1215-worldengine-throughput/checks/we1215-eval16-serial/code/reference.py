"""Unmodified team loop and on-disk images for matched verification."""
import json,hashlib,time,pickle,sys
from pathlib import Path
from rpc import driver
import drive
split,token,model,steps,out=sys.argv[1:]
out=Path(out).resolve()
out.mkdir(parents=True)
scene=next(iter(pickle.loads((drive.ROOT/f'data/sim_engine/scenarios/original/{split}/chunks/{token}.pkl').read_bytes()).values()))
meta=list(scene['metadata']['openscene_data_infos_dict'].values())
cfg=drive.setup(out,split,'NR',int(steps),20261122,steps=='8')
actor=driver(model,20261122)
cams,info=actor.rx()
index=3
rows=[]
def predict(hist):
    global index
    items=[]
    for i,h in enumerate(hist,index-3):
        items.append(dict(h,images={c:Path(h['images'][c]).read_bytes() for c in cams},
                         K={c:meta[i]['cams'][c]['cam_intrinsic'] for c in cams}))
    t=time.monotonic()
    track=actor.call('plan',token,items)
    rows.append(dict(index=index,elapsed=time.monotonic()-t,track=track.tolist(),hashes=[{c:hashlib.sha256(b).hexdigest() for c,b in h['images'].items()} for h in items]))
    print('plan',index,rows[-1]['elapsed'])
    index+=1
    return track
try:
    proof=drive.drive(scene,out,cfg,predict,20261122)
    (out/'proof.json').write_text(json.dumps(dict(info=info,proof=proof,rows=rows),indent=1))
    print('done',proof)
finally:actor.close()
