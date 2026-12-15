"""Join native factor outcomes with fixed observations for local action comparisons."""
import argparse
from pathlib import Path
import numpy as np

from pack_labels import atomic_json
from residual_motion import controls,deform
from residual_panel import BASE,PANEL,ROOT,read,sha
from tracking_geometry import load_vocabulary


def build(fixture=False):
    name='native-fixture' if fixture else 'native'
    dest=BASE/('learning-fixture' if fixture else 'learning')
    dest.mkdir(parents=True,exist_ok=True)
    source=BASE/('fixture' if fixture else 'base')/'chosen.npz'
    with np.load(source) as chosen:
        tokens=chosen['token'];actions=chosen['action'];idx=chosen['indices']
    data=[];fields=[];identity={}
    for ver in ('v1.1','v2.2'):
        folder=BASE/name/ver
        rc=read(folder/'PASS.json')
        if rc['status']!='PASS' or rc['rows']!=len(tokens) or rc['candidates']!=169 or rc['maximum_singleton_error']>1e-8:
            raise ValueError('Native scorer or roster not accepted')
        if rc['sha256']!=sha(folder/'labels.npz'):raise ValueError('Changed native outcomes')
        identity[ver]=rc['sha256']
        with np.load(folder/'labels.npz') as z:
            if not np.array_equal(tokens,z['token']) or not np.array_equal(z['action'],actions) or not np.array_equal(z['controls'],controls()):
                raise ValueError('Incompatible corrections or causal decision')
            data.append(z['metrics'])
            fields.extend([ver+'/'+k for k in z['fields']])
    truth=np.concatenate(data,axis=-1)
    roster=read(PANEL)['rows'];roles=np.array([roster[i]['part'] for i in idx])
    sessions=np.array([roster[i]['session'] for i in idx])
    corpus=ROOT/'cache/corpus-v1/TRAIN'
    order={t:i for i,t in enumerate(np.load(corpus/'tokens.npy'))}
    ri=np.array([order[s] for s in tokens])
    logged=np.load(corpus/'labels.npy',mmap_mode='r')
    words=load_vocabulary();u=controls()
    distances=np.stack([np.linalg.norm(deform(words[a],u)[:,4::5,:2]-logged[row,None,:,:2],axis=-1).mean(-1)
                     for a,row in zip(actions,ri,strict=True)]).astype(np.float32)
    gates=[]
    for ver,which in [('v1.1',('no_at_fault_collisions','drivable_area_compliance')),
                      ('v2.2',('no_at_fault_collisions','drivable_area_compliance','traffic_light_compliance','driving_direction_compliance'))]:
        gates.append((truth[:,:,[fields.index(ver+'/'+k) for k in which]]>=1.-1e-7).all(-1))
    rcols=[fields.index('v1.1/score'),fields.index('v2.2/score_no_ec')]
    dest_file=dest/'supervision.npz';tmp=dest_file.with_suffix('.pending.npz')
    np.savez_compressed(tmp,token=tokens,action=actions,rows=ri,role=roles,session=sessions,
                        native=truth,gate=np.stack(gates,axis=-1),outcome_columns=np.array(rcols),
                        fields=np.array(fields),expert_distance=distances)
    tmp.replace(dest_file)
    atomic_json(dest/'PASS.json',{'status':'PASS','rows':len(tokens),'native_sources':identity,'sha256':sha(dest_file),
             'base_decisions':sha(source),'scope':'TRAIN only; use fit for gradients, val for selection, hold after freeze'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true')
    build(p.parse_args().fixture)
