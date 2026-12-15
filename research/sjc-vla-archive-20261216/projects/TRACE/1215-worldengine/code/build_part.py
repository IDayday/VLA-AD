"""Build original WorldEngine PKLs under the task package from individually verified reconstruction parts."""
import argparse, sys, os, json, hashlib, time, concurrent.futures as cf, multiprocessing, traceback
from pathlib import Path
from catalog import ROOT,write

def init():
    sys.path.insert(0,str(ROOT/'stage/tools'))
    import convert
    import worldengine.utils.dataset_utils.nuplan.digitaltwin_nuplan_converter_navsim_filter

def digest(f):
    with f.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()

def unit(spec):
    sp,asset,tokens,work=spec
    from convert import build
    out=work/'chunks'; proof=work/'receipts'/(asset+'.json')
    records=[];errors=[]
    if proof.exists():
        data=json.loads(proof.read_text())
        assert data['split']==sp and data['asset']==asset
        for r in data['records']:
            path=out/(r['token']+'.pkl')
            if (r['token'] in tokens and path.is_file() and path.stat().st_size==r['size']
                    and digest(path)==r['sha256']):
                records.append(r)
    saved={r['token'] for r in records}
    missing=[t for t in tokens if t not in saved]
    if not missing and len(records)==len(tokens):return len(records),0
    try:
        records+=build(sp,asset,missing,out)
    except Exception as exc:
        # Retry individually to preserve usable windows and identify failing tokens.
        for t in missing:
            try:records+=build(sp,asset,[t],out)
            except Exception as failure:errors.append(dict(token=t,error=repr(failure),trace=traceback.format_exc()[-1800:]))
    assert len(records)+len(errors)==len(tokens)
    write(proof,dict(split=sp,asset=asset,records=records,errors=errors))
    return len(records),len(errors)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('part',help='archive SHA-256');parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    r=json.loads((ROOT/'receipts/extracted'/(args.part+'.json')).read_text())
    sp=r['source'].split('/')[3]
    if sp not in ['navtrain','navtest'] or not r['verified'] or r['sha256']!=args.part:raise ValueError(sp)
    cfg=json.loads((ROOT/'receipts'/f'{sp}-configs.json').read_text())
    stage=Path(json.loads((ROOT/'receipts/staging.json').read_text())['root'])
    assert stage.name==(stage/'.owner').read_text()
    os.environ['WE_ASSETS']=str(stage/'data/sim_engine/assets')
    os.environ['WORLDENGINE_ROOT']=str(ROOT/'stage')
    base=ROOT/'work'/('build-test' if args.smoke else 'build')/sp/args.part
    (base/'chunks').mkdir(parents=True,exist_ok=True);(base/'receipts').mkdir(exist_ok=True)
    assets=sorted(r['units'])
    if args.smoke:assets=assets[:1]
    assert len(assets)==len(set(assets))
    specs=[(sp,key,cfg[key]['tokens'][:2] if args.smoke else cfg[key]['tokens'],base) for key in assets]
    total=sum(len(s[2]) for s in specs)
    built=failed=0;start=time.time()
    if not args.smoke:
        sys.path.insert(0,str(ROOT.parents[1]/'compute-pool'))
        from poollib.monitor import progress
    with cf.ProcessPoolExecutor(args.workers,initializer=init,mp_context=multiprocessing.get_context('spawn')) as ex:
        futures=[ex.submit(unit,s) for s in specs]
        for f in cf.as_completed(futures):
            good,bad=f.result();built+=good;failed+=bad
            print(time.time(),sp,args.part,built,failed,total,flush=True)
            if not args.smoke:progress(built+failed,total,'scene conversion')
    write(base/'summary.json',dict(split=sp,part=args.part,expected=total,units=len(assets),built=built,failed=failed,seconds=time.time()-start))
    if failed or built!=total:raise SystemExit('Review individual records before publication')
if __name__=='__main__':main()
