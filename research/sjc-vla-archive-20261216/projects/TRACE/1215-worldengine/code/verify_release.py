"""Build an exact bill of materials using only complete shards with readback proofs."""
import json,os,hashlib,sys
from pathlib import Path
from catalog import ROOT,write
from unpack import staging,TEAM
from summary import summarize
from available import classify,packs_for
from fetch import rows,ok

def read(path):
    return json.loads((ROOT/path).read_text())

def complete(item):
    sha=item['sha256']
    if not ok(item) or not (ROOT/f'receipts/extracted/{sha}.json').is_file():return False
    if '/assets/part' in item['path'] and 'navtest_failures' not in item['path']:
        return (ROOT/f'receipts/scenes/{sha}.json').is_file()
    return True

def selected(preview=False):
    keys={r['sha256'] for r in rows if complete(r)}
    policy=read('receipts/initial-existing.json')
    frozen={r['sha256']:r for r in policy['sources']}
    assert len(frozen)==28 and sum(r['size'] for r in frozen.values())==policy['source_bytes']==523229747118
    assert frozen=={r['sha256']:r for r in rows if r['sha256'] in frozen}
    missing=frozen.keys()-keys
    if not preview and missing:raise ValueError(f'{len(missing)} verified source files still need preparation')
    return keys

def check(preview=False):
    root=staging()
    keys=selected(preview)
    src=[r for r in rows if r['sha256'] in keys]
    data=summarize(keys)
    if data['issues'] or data['expected_bytes']!=data['staged_source_bytes'] or data['expected_bytes']!=data['verified_source_bytes']:
        raise ValueError('source or extraction validation failed')
    for sp,info in data['coverage'].items():
        assert info['units']==info['complete_units']<=info['configs'] and not info['unknown'] and not info['missing_files']
        if not preview and (sp=='navtest_failures' or len(keys)==len(rows)):
            assert info['units']==info['configs'] and info['mapped']==(288 if sp=='navtest_failures' else info['eligible'])
    assert (ROOT/'work/team-hidden/accepted.json').exists()
    assert (ROOT/'receipts/software.json').read_bytes()==(root/'manifests/software.json').read_bytes()
    index={'navtrain':{},'navtest':{}}
    units={sp:set() for sp in index}
    required={}
    def register(path,size,digest):
        assert path not in required and not Path(path).is_absolute() and '..' not in Path(path).parts
        assert path.startswith(('data/sim_engine/','data/alg_engine/')) and len(digest)==64 and size>=0
        required[path]=[size,digest]
    for item in src:
        sha=item['sha256']
        proof=read('receipts/downloads/'+sha+'.json')
        assert proof['verified'] and all(proof[k]==item[k] for k in ['path','sha256','size'])
        got=read('receipts/extracted/'+sha+'.json')
        assert got['source']==item['path'] and got['verified'] and got['sha256']==sha
        for path,(length,digest) in got['files'].items(): register(path,length,digest)
        if item['path'].endswith('all_scenarios.pkl'):
            section,name=item['path'].split('/')[-3:-1]
            loc='packs/'+section+'--'+name+'.json'
            pack=read('receipts/'+loc)
            if pack['sha256']!=sha or pack['issues'] or not pack['count']:raise ValueError('verify official pack '+name)
            assert pack==json.loads((root/'manifests'/loc).read_text())
        if '/assets/part' in item['path'] and 'navtest_failures' not in item['path']:
            scenes=read('receipts/scenes/'+sha+'.json')
            assert scenes['part']==sha and scenes['failed']==0 and scenes['expected']==scenes['built']==len(scenes['files'])
            sp=scenes['split'];assert sp==item['path'].split('/')[3]
            units[sp].update(got['units'])
            for token,row in scenes['files'].items():
                assert token not in index[sp] and row['token']==token and row['unit'] in got['units']
                index[sp][token]=row
                register(f'data/sim_engine/scenarios/original/{sp}/chunks/{token}.pkl',row['size'],row['sha256'])
    for sp,records in index.items():
        configs=read('receipts/'+sp+'-configs.json')
        expected={k:asset for asset in units[sp] for k in configs[asset]['tokens']}
        assert expected=={k:r['unit'] for k,r in records.items()}
        assert len(records)==data['coverage'][sp]['mapped']
    if set(index['navtest'])&set(index['navtrain']):raise ValueError('split overlap')
    recovered={sp:{t:r['nuplan_recovered_frames'] for t,r in group.items() if r.get('nuplan_recovered_frames')}
               for sp,group in index.items()}
    official=classify(index)
    packs=packs_for(index)
    report=dict(official=official,pack_entries={k:r['available'] for k,r in packs.items()},
                source_paths=sorted(r['path'] for r in src),
                verified=True,full=len(keys)==len(rows),scope='preview' if preview else 'release',
                sources=sorted(keys),downloaded_bytes=data['verified_source_bytes'],parts=data['coverage'],
                scenes={k:len(v) for k,v in index.items()},files=len(required),expanded_bytes=sum(x[0] for x in required.values()))
    if not preview:
        assert report['parts']['navtest']['parts']>=10 and report['parts']['navtrain']['parts']>=2
        assert report['scenes']['navtest']>=8017 and report['scenes']['navtrain']>=1355
        if len(keys)==28:
            assert report['scenes']==dict(navtest=8017,navtrain=1355)
            assert official['counts']==dict(train=1355,val=0,test=8017)
            assert report['parts']['navtest']['complete_units']==991 and report['parts']['navtrain']['complete_units']==162
        assert len([r for r in src if '/assets/part' not in r['path']])==13
        if report['full']:assert report['scenes']==dict(navtest=12146,navtrain=103270)
    return {'data-files.json':required,'navtrain-scenes.json':index['navtrain'],'navtest-scenes.json':index['navtest'],
            'recovered-frames.json':recovered,'available-packs.json':packs,'publication.json':report}
if __name__=='__main__':
    d=check('--preview' in sys.argv)['publication.json']
    print(d['scope'],d['scenes'],len(d['sources']),d['downloaded_bytes'])
