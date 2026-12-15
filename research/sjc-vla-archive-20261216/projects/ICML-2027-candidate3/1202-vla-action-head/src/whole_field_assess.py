"""Compare complete-pattern models with the strongest previously frozen pairwise opponents."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

from pack_labels import atomic_json
from paired_motion_assess import source,predictions,val_points,small_values,choices,outcomes,paired,CAPS,CENTER,SEEDS
from residual_panel import BASE,ROOT,read,sha
from whole_field import RECIPES

OUT=ROOT/'evidence/whole-field-study-v1'
DATA=BASE/'learning/supervision.npz'
FIRST=ROOT/'evidence/paired-motion-study-v1/selection.json'
FULL=ROOT/'runs/whole-field-study-v1'
PAIRS=ROOT/'runs/paired-motion-study-v1'


def freeze(a):
    table=source(a.data,'val');n=len(table['index']);base_choice=np.full((4,n),CENTER)
    r,h=small_values(table,base_choice)
    frozen={};start=read(FIRST)
    for cap in CAPS:
        old=start['groups'][str(cap)]
        frozen[str(cap)]={key:{**old[key],'study':'pairs'} for key in ('joint_or_generative','marginal','original')}
        for recipe in RECIPES:
            frozen[str(cap)][recipe]={'method':recipe,'study':'full','work':{'keep':True},'score':r,'harm':h}
        frozen[str(cap)]['full_direct']={'method':'ordered12/joint','study':'full','work':{'keep':True},'score':r,'harm':h}
    for recipe in RECIPES:
        pred=predictions(a.full,recipe,table['index'])
        mode='cut' if recipe.startswith('ordered') else 'bern'
        for kind in (mode,'joint','free'):
            group=recipe if kind==mode else 'full_direct'
            for setting,chosen in val_points(pred,kind,table):
                perf,harm=small_values(table,chosen)
                for cap in CAPS:
                    current=frozen[str(cap)][group]
                    if harm<=cap+1e-12 and (perf,-harm)>(current['score'],-current['harm']):
                        frozen[str(cap)][group]={'study':'full','method':recipe+'/'+kind,'work':setting,'score':perf,'harm':harm}
    for levels in frozen.values():
        levels['strongest_joint']=max((levels[k] for k in ('joint_or_generative','marginal','product12','full_direct')),
                                      key=lambda x:(x['score'],-x['harm'],x['method']))
    result={'status':'PASS','groups':frozen,'validation':n,'recordings':len(set(table['session'])),
            'previous_preselection':sha(FIRST),'data':sha(a.data),'full':sha(a.full/'PASS.json'),'pairs':sha(a.pairs/'PASS.json')}
    a.out.mkdir(parents=True,exist_ok=True);p=a.out/'selection.json'
    if p.exists() and read(p)!=result:raise ValueError('Cannot change a frozen whole-field selection')
    if not p.exists():atomic_json(p,result)
    print('frozen',sha(p),flush=True)


def test(a):
    first=a.freeze or a.out/'selection.json'
    fixed=read(first)
    if not a.alternate and (sha(a.data)!=fixed['data'] or sha(a.full/'PASS.json')!=fixed['full']
                            or sha(a.pairs/'PASS.json')!=fixed['pairs']):
        raise ValueError('Whole-field validation binding changed')
    dest=a.out/a.tag;dest.mkdir(parents=True,exist_ok=True)
    access=dest/'first-access.json'
    if not access.exists():atomic_json(access,{'opened_utc':datetime.now(timezone.utc).isoformat(),'freeze_sha256':sha(first)})
    t=source(a.data,'hold');cache={};est={};ids={}
    if len(t['index'])!=1280 or len(set(t['session']))!=20:raise ValueError('Invalid source holdout')
    for cap,op in fixed['groups'].items():
        chosen={}
        for group,row in op.items():
            job=row['method'];work=row['work']
            if work.get('keep') or 'constant' in work:
                act=np.full((len(SEEDS),len(t['index'])),work.get('constant',CENTER),dtype=np.int16)
            else:
                recipe,kind=job.split('/')
                root=a.full if row['study']=='full' else a.pairs
                key=(row['study'],recipe)
                if key not in cache:cache[key]=predictions(root,recipe,t['index'])
                act=choices(cache[key],kind,work)
            ids[str(cap)+'-'+group]=act;chosen[group]=outcomes(t,act)
        pairs=[('ordered12','strongest_joint'),('ordered12','original'),('ordered12','product12'),
               ('ordered12','full_direct'),('ordered4','product4'),('product12','original')]
        est[cap]={i+'__'+j:paired(chosen[i],chosen[j],t['session']) for i,j in pairs}
    primary=est['0.02']['ordered12__strongest_joint']
    passed=bool(primary['score']['difference']>=.0035 and primary['score']['ci95'][0]>0 and
                primary['harm']['arm']<=.03 and primary['harm']['difference']<=.005)
    atomic_json(dest/'summary.json',{'status':'PASS','phase':a.tag,'whole_field_admission':passed,'frozen':sha(first),
                       'rows':len(t['index']),'recordings':len(set(t['session'])),'caps':est,'operating_points':fixed['groups']})
    np.savez_compressed(dest/'selected.npz',token=t['token'],**ids)
    print(a.tag,passed,primary['score'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('select','hold'))
    p.add_argument('--full',type=Path,default=FULL);p.add_argument('--pairs',type=Path,default=PAIRS)
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--freeze',type=Path);p.add_argument('--tag',default='original-hold');p.add_argument('--alternate',action='store_true')
    a=p.parse_args();freeze(a) if a.phase=='select' else test(a)
