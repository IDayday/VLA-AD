"""Score the VLA's actual shortlist and pair its tracked motions in consecutive TRAIN observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np

import clean_bank_score as native
from clean_bank import score
from policy_credit_panel import BASE,PANEL
from recourse_native import ec_matrix
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary


class Capture:
    def __init__(self,simulator):
        self.instance=simulator
        self.last=None

    def __getattr__(self,name):
        return getattr(self.instance,name)

    def simulate_proposals(self,targets,ego):
        result=self.instance.simulate_proposals(targets,ego)
        if len(targets) in (65,66):self.last=result[1:65].copy()
        return result


def initialize(ver):
    global VERSION,TRACE
    VERSION=ver
    score.initialize(ver,'TRAIN',.1,BASE/('native-runtime-'+ver))
    native.poses=load_vocabulary().astype(np.float64)
    TRACE=Capture(score.simulator);score.simulator=TRACE


def block_work(block):
    if VERSION=='v2.2':
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    matrices=[];edges=[];features=[];times=[];previous=None;ec_checked=0;maxerr=0.
    for i in block:
        record=ROWS[i];token=record['token'];ids=MENUS[i]
        log,path=LOC[token];cache=score.load_cache(path);score.verify_cache_identity(cache,VERSION,log,token)
        values=native.vectorized_labels(cache,ids,VERSION)
        now=TRACE.last
        if now is None or now.shape!=(64,41,11):raise ValueError('Wrong tracked action state capture')
        clock=(cache.timepoint.time_us if VERSION=='v2.2' else cache.ego_state.time_point.time_us)
        choice=(i*43+7)%64
        raw=native.native_labels(cache,ids[choice],VERSION,'TRAIN',log,token)
        maxerr=max(maxerr,float(np.abs(raw-values[choice]).max()))
        if maxerr>1e-8:raise ValueError('Official singleton candidate score differs')
        if VERSION=='v2.2' and previous is not None:
            j,old,old_us=previous
            if record['block']!=ROWS[j]['block'] or record['frame_index']!=ROWS[j]['frame_index']+1 or record['log']!=ROWS[j]['log']:
                raise ValueError('Pair crossed a history segment')
            gap=(clock-old_us)*1e-6
            if gap<=0:raise ValueError('Non-increasing observation clock')
            if gap<=.55:
                shift=round(gap/.1)
                if not 1<=shift<=5:raise ValueError(f'Unexpected adjacent native time difference {gap}')
                prior=old[:,shift:];cur=now[:,:-shift];time=np.arange(cur.shape[1])*.1
                mat,margins,_=ec_matrix(prior,cur,time)
                rng=np.random.default_rng(i+641)
                spot=np.unique(np.r_[np.argsort(margins,axis=None)[:4],rng.integers(4096,size=8),0,4095])
                aa,bb=np.unravel_index(spot,mat.shape)
                direct=ego_is_two_frame_extended_comfort(cur[bb],prior[aa],time)
                np.testing.assert_array_equal(mat[aa,bb],direct)
                ec_checked+=len(spot);edges.append((j,i));matrices.append(np.packbits(mat.reshape(-1)))
        previous=(i,now,clock);features.append(values.astype(np.float32));times.append(clock)
    return {'index':np.asarray(block,dtype=np.int32),'metrics':np.stack(features),'clock':np.array(times),
            'edges':np.asarray(edges,dtype=np.int32).reshape(-1,2),
            'bits':np.asarray(matrices,dtype=np.uint8).reshape(-1,512)},maxerr,ec_checked


def main(a):
    global ROWS,MENUS,LOC
    ROWS=read(PANEL)['rows'];features=BASE/('fixture' if a.fixture else 'TRAIN')
    frozen=read(features/'PASS.json')
    if frozen['contains_outcomes'] or sha(features/'menu.npz')!=frozen['menu_sha256']:raise ValueError('Changed policy choices')
    with np.load(features/'menu.npz') as z:
        ix=z['indices'];tokens=z['token'];MENUS=z['ids']
    if not np.array_equal(ix,np.arange(len(ix))) or len(set(tokens))!=len(tokens) or list(tokens)!=[ROWS[i]['token'] for i in ix]:
        raise ValueError('Feature sources differ from the frozen roster')
    if (np.diff(np.sort(MENUS,axis=1),axis=1)==0).any():raise ValueError('Duplicate physical candidates')
    full,_,_=score.population('TRAIN',a.version);LOC={t:full[t] for t in tokens}
    blocks=[]
    for index in ix.tolist():
        if not blocks or ROWS[index]['block']!=ROWS[blocks[-1][0]]['block']:blocks.append([])
        blocks[-1].append(index)
    folder=BASE/('native-fixture' if a.fixture else 'native')/a.version;folder.mkdir(parents=True,exist_ok=True)
    seal={'panel':sha(PANEL),'shortlist':frozen['menu_sha256'],'code':sha(Path(__file__)),'native':sha(Path(native.__file__)),
          'version':a.version,'blocks':len(blocks),'action_interval':.1}
    if (folder/'seal.json').exists() and read(folder/'seal.json')!=seal:raise ValueError('Changed policy credit experiment')
    if not (folder/'seal.json').exists():score.dump(folder/'seal.json',seal)
    # Small temporal segments are grouped for CPFS traffic; each segment has its own adjacency boundary.
    batches=[blocks[i:i+12] for i in range(0,len(blocks),12)]
    todo=[]
    for j,b in enumerate(batches):
        f=folder/f'block-{j:04d}.npz'
        if f.with_suffix('.json').exists():
            if read(f.with_suffix('.json'))['sha256']!=sha(f):raise ValueError('Invalid prior outcome shard')
        else:todo.append((j,b))
    if todo:
        with ProcessPoolExecutor(max_workers=min(a.workers,len(todo)),mp_context=mp.get_context('fork'),
                                 initializer=initialize,initargs=(a.version,)) as pool:
            for (j,_),(pieces,error,checked) in zip(todo,pool.map(batch_work,[b for _,b in todo]),strict=True):
                path=folder/f'block-{j:04d}.npz';tmp=path.with_suffix('.pending.npz')
                np.savez_compressed(tmp,**pieces);tmp.replace(path)
                score.dump(path.with_suffix('.json'),{'sha256':sha(path),'error':error,'EC_checks':checked})
    data={};errors=[];ec_checks=0
    for j in range(len(batches)):
        path=folder/f'block-{j:04d}.npz';proof=read(path.with_suffix('.json'));errors.append(proof['error']);ec_checks+=proof['EC_checks']
        with np.load(path) as z:
            for k in z.files:data.setdefault(k,[]).append(z[k])
    merged={k:np.concatenate(v) for k,v in data.items()};fields=score.V1_FIELDS if a.version=='v1.1' else native.V2_FIELDS
    if not np.array_equal(merged['index'],ix) or merged['metrics'].shape!=(len(ix),64,len(fields)):
        raise ValueError('Incomplete causal shortlist outcomes')
    f=folder/'feedback.npz';tmp=f.with_suffix('.pending.npz')
    np.savez_compressed(tmp,token=tokens,ids=MENUS,fields=np.array(fields),**merged);tmp.replace(f)
    score.dump(folder/'PASS.json',{'status':'PASS','version':a.version,'rows':len(ix),'scored_commands':len(ix)*64,
                 'official_singletons':len(ix),'max_error':max(errors),'adjacencies':len(merged['edges']),
                 'true_pair_cells':len(merged['edges'])*4096,'individual_EC_checks':ec_checks,'sha256':sha(f)})


def batch_work(blocks):
    result=[block_work(b) for b in blocks]
    pieces={k:np.concatenate([r[0][k] for r in result]) for k in result[0][0]}
    return pieces,max(r[1] for r in result),sum(r[2] for r in result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--version',required=True,choices=('v1.1','v2.2'))
    p.add_argument('--workers',type=int,default=48);main(p.parse_args())
