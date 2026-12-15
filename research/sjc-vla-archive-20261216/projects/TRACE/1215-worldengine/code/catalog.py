"""Read only explicit scalar fields from published YAML. Never instantiate Python YAML tags."""
import hashlib, tarfile, json, re, collections, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAV=ROOT.parents[1]/'ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/script/config'
META=json.loads((ROOT/'receipts/upstream.json').read_text())
ASSETS='data/sim_engine/assets/'
def write(path, data):
    path=Path(path); path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+'.new')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n');tmp.replace(path)
def cfg(split):
    file=ASSETS+split+'/configs.tar.gz'
    row=next(x for x in META['files'] if x['rfilename']==file)
    path=ROOT/'original'/file
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['lfs']['sha256']
    out={}
    with tarfile.open(path) as t:
        for i in t:
            if i.isdir():continue
            assert i.isfile() and i.size < 2**20
            content=t.extractfile(i).read().decode()
            def val(field):return re.search('^'+field+r': (.+)$',content,re.M)[1].strip()
            key=val('road_block_name');log=val('central_log')
            assert re.fullmatch(r'2021[.0-9]+_veh-\d+_\d+_\d+-[0-9a-f]{16}', key) and key.startswith(log+'-')
            assert i.name==split+'/configs/'+key+'.yaml' and key not in out
            tokens=re.findall(r"^- ['\"]?([0-9a-f]{16})['\"]?$",content.split('central_tokens:\n')[1].split('city:')[0],re.M)
            assert tokens and key.endswith(tokens[0]),i.name
            out[key]={'log':log,'tokens':tokens,'city':val('city'),'sha256':hashlib.sha256(content.encode()).hexdigest()}
    return out
def make():
    records={}; stats={}; tokens={};official={}
    base=NAV/'common/train_test_split/scene_filter'
    for name,count in [('navtrain',103288),('navtest',12146)]:
        official[name]=set(re.findall(r'[a-f0-9]{16}',(base/(name+'.yaml')).read_text().split('tokens:\n')[1]))
        assert len(official[name])==count
    raw=(NAV/'training/default_train_val_test_log_split.yaml').read_text()
    tr,va=raw.split('val_logs:');va=va.split('test_logs:')[0]
    train,val=[set(re.findall(r'2021[.0-9]+_veh-\d+_\d+_\d+',i)) for i in (tr,va)]
    for sp in ('navtrain','navtest','navtest_failures'):
        rec=records[sp]=cfg(sp);keys=tokens[sp]=collections.defaultdict(list)
        for a,x in rec.items():
            for token in x['tokens']:keys[token].append(a)
        target=official['navtrain' if sp=='navtrain' else 'navtest']
        stats[sp]=dict(units=len(rec),listed=sum(map(len,keys.values())),tokens=len(keys),logs=len(set(x['log'] for x in rec.values())),matched=len(target&keys.keys()),extra=len(keys.keys()-target),missing=len(target-keys.keys()),multiple=sum(len(v)>1 for v in keys.values()))
        if sp=='navtrain':
            for split,logs in [('train',train),('val',val)]:
                stats[sp][split]=sum(rec[keys[t][0]]['log'] in logs for t in target&keys.keys())
        write(ROOT/f'receipts/{sp}-configs.json',rec)
        write(ROOT/f'receipts/{sp}-missing.json',sorted(target-keys.keys()))
    ft,nt=records['navtest_failures'],records['navtest']
    delta=tokens['navtest_failures'].keys()-tokens['navtest'].keys()
    stats['failures']=dict(same_name=len(ft.keys()&nt.keys()),same_config=sum(ft[i]==nt.get(i) for i in ft),extra_tokens=len(delta),overlap_tokens=len(tokens['navtest'].keys()&tokens['navtest_failures'].keys()))
    write(ROOT/'receipts/coverage.json',stats)
    print(json.dumps(stats,indent=1))
    files=[]
    for r in META['files']:
        f=r['rfilename']
        if f.startswith(ASSETS) or f.startswith('data/sim_engine/scenarios/') or f in ['data/alg_engine/ckpts/nuplan.ckpt','data/alg_engine/test_8192_kmeans.npy']:
            if f.startswith(ASSETS+'navtest_failures/assets/') and not delta and ft==nt:continue
            assert not f.startswith('/') and '..' not in Path(f).parts
            files.append(dict(path=f,size=r['size'],sha256=r['lfs']['sha256']))
    write(ROOT/'receipts/selected.json',files); print('selected',len(files),sum(r['size'] for r in files))
if __name__=='__main__': make()
