"""Read back team release metadata, verify representative scene content and audit local HTML links."""
import hashlib,json,os,sys,stat
from pathlib import Path
from html.parser import HTMLParser
sys.path.insert(0,'code')
from catalog import ROOT,write
from watch import locked
from publish import TEAM,release_root
from verify_release import read
from report import generate,out
from concurrent.futures import ThreadPoolExecutor
import urllib.parse

def audit():
    assert release_root()==TEAM and (TEAM.stat().st_mode & 0o005)==0o005
    status=read('receipts/released.json')
    assert status['inode']==TEAM.stat().st_ino and not status['full']
    assert not locked('fetch') and (ROOT/'work/fetch.pause').is_file()
    assert all(x['matched'] for x in status['test']['versions'].values()) and status['test']['images']==128
    snapshot=json.loads((TEAM/'manifests/publication.json').read_text())
    inputs=read('receipts/initial-existing.json')
    assert snapshot==read('receipts/release-qa.json')
    assert set(snapshot['sources'])=={r['sha256'] for r in inputs['sources']}
    shipped=json.loads((TEAM/'manifests/software.json').read_text())
    assert shipped==read('receipts/software.json')
    inventory=read('receipts/inventory-final.json')
    for sp,n in status['scenes'].items():
        assert n==inventory[sp]['available'] and inventory[sp]['validated_files']
    assert inventory['base']==str(TEAM)
    for n in ('README.md','bin/we','tools/convert.py','tools/nuplan_frame.py','tools/bwm.py','tools/drive.py','evaluation/score.py','tools/inventory.py'):
        f=TEAM/n
        assert hashlib.sha256(f.read_bytes()).hexdigest()==shipped[n]['sha256']
        assert f.stat().st_mode&stat.S_IROTH
    files=json.loads((TEAM/'manifests/data-files.json').read_text())
    source_samples={}
    for r in inputs['sources']:
        s=r['sha256']
        if '/assets/part' in r['path']:
            ext=read('receipts/extracted/'+s+'.json')
            paths=sorted(ext['files'],key=lambda x:ext['files'][x][0])
            targets=[paths[len(paths)//2]]
            if 'navtest_failures' not in r['path']:
                scenes=read('receipts/scenes/'+s+'.json')
                token=next(iter(scenes['files']))
                targets.append('data/sim_engine/scenarios/original/'+scenes['split']+'/chunks/'+token+'.pkl')
            source_samples[r['path']]=targets
    source_samples['weights']=['data/alg_engine/ckpts/nuplan.ckpt','data/alg_engine/test_8192_kmeans.npy']
    def verify(path):
        f=TEAM/path
        assert not f.is_symlink() and f.stat().st_size==files[path][0] and f.stat().st_mode&stat.S_IROTH
        with f.open('rb') as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==files[path][1]
        return f.stat().st_size
    sample=[p for paths in source_samples.values() for p in paths]
    with ThreadPoolExecutor(3) as pool:checked=sum(pool.map(verify,sample))
    write(ROOT/'receipts/release-sample.json',dict(bytes=checked,files=len(sample),source_samples=source_samples))
    monitor=read('receipts/monitor.json')
    monitor.update(verified=len(inputs['sources']),converted_parts=len(read('receipts/existing-conversion.json')['parts']),
                   extracted=len(inputs['sources']),status='download paused, initial offline release verified',
                   release=str(TEAM),available=status['scenes'],release_time=status['verified_at'])
    write(ROOT/'receipts/monitor.json',monitor)
    generate()
    class Links(HTMLParser):
        def __init__(self):
            super().__init__();self.refs=[];self.ids=set()
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            for n in ['href','src']:
                if n in attrs:self.refs.append(attrs[n])
            if 'id' in attrs:self.ids.add(attrs['id'])
    text=(out/'report.html').read_text()
    audit=Links();audit.feed(text)
    for ref in audit.refs:
        if ref.startswith('#'):assert ref[1:] in audit.ids
        elif not ref.startswith('https://'):assert (out/urllib.parse.unquote(ref)).exists(),ref
    for k in ['navtrain','navtest']:assert format(status['scenes'][k],',') in text
    assert '完整 NAVTEST 和先行下载' not in text and '首版已发布' in text
    print('QA OK',len(audit.refs),'links,',len(sample),'sample hashes,',status['scenes'],snapshot['official'])
if __name__=='__main__':audit()
