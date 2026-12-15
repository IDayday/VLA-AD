"""Exercise the shipped CLI directly in the publication tree, from a clean working directory."""
import sys,os,json,subprocess,hashlib
from pathlib import Path
sys.path.insert(0,'code')
from catalog import ROOT,write
from publish import release_root
from unpack import TEAM

def read(path):return json.loads(path.read_text())
dst=release_root()
label=sys.argv[1]
work=ROOT/'work'/('inventory-'+label);work.mkdir(exist_ok=False)
os.chdir(work)
env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','WE_ASSETS','WE_CHECKPOINT_ROOT','WORLDENGINE_ROOT','WE_DEV_OVERLAY')}
env['WE_WORK']=str(work/'cache')
def query(*args):
    return json.loads(subprocess.check_output([str(dst/'bin/we'),'inventory',*args],text=True,env=env))
pub=read(dst/'manifests/publication.json')
res={}
for split,count in pub['scenes'].items():
    rows=read(dst/'manifests'/(split+'-scenes.json'))
    cfg=read(dst/'manifests'/(split+'-configs.json'))
    sample=next(t for r in cfg.values() for t in r['tokens'] if t not in rows)
    assert not query(split,'--token',sample)['available']
    one=query(split,'--token','ddc1271ea57154bc' if split=='navtest' else '1fa6b58828545c76')
    assert one['eligible'] and one['available']
    manifest=work/(split+'.txt')
    args=[split,'--steps','8','--manifest',str(manifest)]
    if dst==TEAM:args+=['--verify-files']
    report=query(*args)
    assert report['selected']==count==report['available_scenes']
    assert [Path(x).stem for x in manifest.read_text().splitlines()]==sorted(rows)
    strict=query(split,'--exclude-recovered')
    long=query(split,'--steps','12')
    assert strict['selected']==sum(not r.get('nuplan_recovered_frames') for r in rows.values())
    assert long['selected']==sum(r['length']>=16 for r in rows.values())
    res[split]=dict(available=count,max12=long['selected'],without_recovery=strict['selected'],missing_example=sample,validated_files=report['verified'])
for key in ('train','val'):
    assert query('navtrain','--subset',key)['selected']==pub['official']['counts'][key]
asset=query('navtest_failures','--verify-files')
assert asset['available_scenes']==288
res['navtest_failures']=asset['available_scenes']
out=work/'small.txt'
small=query('navtrain','--subset','train','--steps','8','--limit','2','--manifest',str(out))
assert len(out.read_text().splitlines())==2
packs=read(dst/'manifests/available-packs.json')
for k,v in packs.items():
    assert (dst/v['path']).is_file() and len(v['ids'])==v['available']==pub['pack_entries'][k]
res['usable_packed_entries']=sum(pub['pack_entries'].values())
res['base']=str(dst)
write(ROOT/'receipts'/f'inventory-{label}.json',res);print(res)
