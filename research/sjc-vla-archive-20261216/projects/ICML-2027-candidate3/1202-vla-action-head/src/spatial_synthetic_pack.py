"""Pack accepted action observations and simulator supervision with a verified row-action join."""
import argparse
from pathlib import Path
import numpy as np

from pack_labels import atomic_json
from residual_panel import read,sha
from spatial_synthetic_panel import BASE,PANEL
from tracking_geometry import load_vocabulary


def main(a):
    part='fixture' if a.fixture else f'tier-{a.tier:02d}'
    src=BASE/part
    nat=BASE/('native-fixture' if a.fixture else f'native-{a.tier:02d}')
    out=BASE/('packed-fixture' if a.fixture else f'packed-{a.tier:02d}')
    out.mkdir(parents=True,exist_ok=True)
    obs=read(src/'PASS.json');truth=read(nat/'PASS.json')
    seal={'observations':sha(src/'PASS.json'),'native':sha(nat/'PASS.json'),'code':sha(Path(__file__))}
    if (out/'PASS.json').is_file():
        if read(out/'PASS.json')['seal']!=seal:raise ValueError('Packed source changed')
        return
    if (obs['panel']!=sha(PANEL) or truth['renderer_inputs']!=obs['panel'] or truth['maximum_error']>1e-8
        or truth['output']!=sha(nat/'feedback.npz')):raise ValueError('Unverified renderer or native outcomes')
    with np.load(nat/'feedback.npz') as z:
        y=z['metrics'];ids=z['ids'];uids=z['uid'];indices=z['index'];fields=z['fields']
    entries=read(PANEL)['rows']
    if not np.array_equal(uids,[entries[i]['uid'] for i in indices]):raise ValueError('Lost source split')
    feat=np.lib.format.open_memmap(out/'features.pending.npy',mode='w+',dtype=np.float16,shape=(len(ids),64,588))
    voc=load_vocabulary()[:,4::5]
    base=[];teacher=[];offset=0
    for data in obs['blocks']:
        p=Path(data['path'])
        if sha(p)!=data['sha256']:raise ValueError('Changed action features')
        with np.load(p) as z:
            sl=slice(offset,offset+data['rows'])
            for left,right in [(ids[sl],z['ids']),(uids[sl],z['uid']),(indices[sl],z['index'])]:
                np.testing.assert_array_equal(left,right)
            feat[sl]=z['features'];base.extend(z['base'])
            target=z['teacher_poses'][:,None,:,:]
            prediction=voc[z['ids']]
            diff=prediction-target
            error=np.linalg.norm(diff[...,:2],axis=-1)+.3*(1-np.cos(diff[...,2]))
            teacher.extend(error.mean(-1))
        offset=sl.stop
    if offset!=len(ids) or fields[-1]!='score_no_ec':raise ValueError('Incomplete menu-target join')
    feat.flush();del feat
    features=out/'features.npy';(out/'features.pending.npy').replace(features)
    p=out/'data.npz';temp=p.with_suffix('.pending.npz')
    np.savez_compressed(temp,index=indices,uid=uids,ids=ids,metrics=y,fields=fields,teacher_cost=teacher,base=base,
        role=[entries[i]['part'] for i in indices],session=[entries[i]['session'] for i in indices],
        parent=[entries[i]['origin'] for i in indices])
    temp.replace(p)
    atomic_json(out/'PASS.json',{'status':'PASS','seal':seal,'rows':len(ids),'metadata':sha(p),'features_sha':sha(features),
                         'shape':[len(ids),64,588],'teacher_cost':'mean Euclidean metres plus 0.3*(1-cos yaw difference)'})
    print(part,len(ids),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--tier',type=int,default=0);main(p.parse_args())
