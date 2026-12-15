"""Cross-check the unmodified scene, shard and member lists, without loading any trajectories."""
from download import ROOT, digest, log
import csv, collections, json, gzip, hashlib, os, re
from pathlib import Path, PurePosixPath
src=ROOT/'original'
receipts=ROOT/'receipts'
dst=Path('/mnt/data/navsim/trajectories')
expected=json.loads((receipts/'expected.json').read_text())
raw=[f for f in expected if '/weights/' not in f['path']]
archive_files=[f for f in expected if '/weights/' in f['path']]
drive=src/'DriveSTA'
def checkfile(path,row):
    if path.is_symlink() or path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:
        raise ValueError(f'bad file {path}')
def write_json(f,data):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(f)
def members(archive,base=drive):
    with gzip.open(base/'manifests/shards'/(archive+'.files.jsonl.gz'),'rt') as f:
        for line in f:
            row=json.loads(line)
            p=row['path']; q=PurePosixPath(p)
            if not p.startswith('data/') or '..' in q.parts or str(q)!=p or not re.fullmatch('[0-9a-f]{64}',row['sha256']):
                raise ValueError('invalid path/checksum')
            yield p,(row['size'],row['sha256'])
def read_inv():
    return json.loads((receipts/'inventory.json').read_text())
def audit():
    for r in raw:
        if r['path'].startswith('DriveSTA/'): checkfile(src/r['path'],r)
    ref=json.loads((drive/'docs/release/archives.json').read_text())
    byname={r['path']:r for r in ref['archives']}
    with (drive/'manifests/scene_to_shard.csv').open(newline='') as f:
        scene_rows=[r for r in csv.DictReader(f) if r['dataset']=='navtrainval']
    assert len(scene_rows)==len({r['token'] for r in scene_rows})==103288
    markers=collections.Counter(r['high_bank_marker'] for r in scene_rows)
    splits=collections.Counter(r['split'] for r in scene_rows)
    byscene={r['scene_path']:r for r in scene_rows}
    assert len(byscene)==len(scene_rows)
    found={}; paths=set(); out=[]
    for r in archive_files:
        a=byname[r['path'][len('DriveSTA/'):]]
        assert a['bytes']==r['bytes'] and a['archive_sha256']==r['sha256']
        n=0; b=0; scenes=collections.Counter(); archive=a['archive']
        for p,(size,h) in members(archive):
            if p in paths: raise ValueError(p)
            paths.add(p); n+=1; b+=size
            if a.get('dataset')=='navtrainval':
                directory,leaf=p.rsplit('/',1)
                scene=byscene[directory]
                assert scene['shard']==archive and directory=='data/trajectories/navtrainval/scenes/'+scene['split']+'/'+scene['token']
                scenes[directory]+=1
                if leaf=='candidates.npy': found[directory]=1
            elif archive!='drivetraj_metadata.tar.gz': raise ValueError(archive)
        assert n==a['files'] and b==a['source_bytes'] and len(scenes)==a.get('scenes',0)
        assert all(int(byscene[d]['file_count'])==v for d,v in scenes.items())
        out.append(dict(**r,archive=archive,members=n,source_bytes=b,scenes=len(scenes)))
    assert found.keys()==byscene.keys()
    summary=dict(archives=out,scenes=len(byscene),original_splits=splits,original_markers=markers,
        download_files=len(expected),download_bytes=sum(r['bytes'] for r in expected),
        source_files=len(paths)+len(raw),source_bytes=sum(r['source_bytes'] for r in out)+sum(r['bytes'] for r in raw))
    write_json(receipts/'inventory.json', summary)
    log('validated inventory', {k:v for k,v in summary.items() if k!='archives'})
if __name__=='__main__': audit()
