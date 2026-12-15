"""Read the original and candidate receipts; compare every trusted retained image by SHA."""
import json,sys
from pathlib import Path
T=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(T/'ops'),str(T/'code')]
from stats import summarize,read
from diff import paired
from verify import audit
import store
def match(dest,full=False):
    base=T/'runs/we1215-mine16-02/mine/00-lanes4'
    x=read(dest/'config.json'); ref=read(base/'config.json')
    for k in ('driver','version','seed','mode','cameras','save','threshold','split','steps','render_all'):
        assert x[k]==ref[k],k
    if full:assert x['tokens']==ref['tokens']
    stats=summarize(dest)
    diffs=paired(dest,base)
    assert set(diffs)==set(x['tokens'])
    fields=('plans','scores','poses','selected','frames')
    differences={k:sum(bool(d[k]) for d in diffs.values()) for k in fields}
    differences['image_count']=sum(len(d['frames']) for d in diffs.values())
    print(dest,differences,flush=True)
    retained=0
    for k in x['tokens']:
        a,b=[read(p/k/'accepted.json') for p in (dest,base)]
        assert a['token']==b['token']==k and a['asset']==b['asset']
        assert len(a['hashes'])==len(b['hashes'])==x['steps']+3
        if not any(differences.values()):
            assert a['hashes']==b['hashes'] and a['plans']==b['plans'] and a['scores']==b['scores'] and a['selected']==b['selected']
            retained+=len(a['selected'])
            if a['selected']:assert a['archive']['jpeg_bytes']==b['archive']['jpeg_bytes']
    result=dict(status='FAIL' if any(differences.values()) else 'PASS',differences=differences,stats=stats,
                errors={k:v for k,v in diffs.items() if any(v[f] for f in fields)},saved=retained)
    name=dest.relative_to(T).as_posix().replace('/','-')
    if result['status']=='PASS':
        audit(dest)
        if full:
            from compare import cell
            result['device_proof']=cell(dest.parents[1].name,'mine')
        print('throughput',stats['per_s'],'per card',flush=True)
    store.atomic(T/'tuning/checks'/(name+'.json'),result)
    assert result['status']=='PASS',list(result['errors'])[:8]
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x!='--full':match(Path(x).resolve(),'--full' in sys.argv)
