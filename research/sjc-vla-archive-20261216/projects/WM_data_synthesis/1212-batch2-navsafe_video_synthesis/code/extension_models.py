"""Fetch a small allowlist of textured CC0 road props from Poly Haven."""
import json
from hashlib import md5,sha256
from pathlib import Path
import subprocess,time

from geometry import save_json

ROOT=Path(__file__).resolve().parents[1]/'inputs/extension-assets'
NAMES=('old_tyre','wooden_crate_01','plastic_crate_01','cardboard_box_01','barrel_03','trashbag','metal_trash_can')


def fetch(url,path,expected=None):
    if not path.is_file():
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix(path.suffix+'.part')
        subprocess.run(['curl','-fsSL','--proto','=https','--proto-redir','=https','--max-time','40',
                    '--max-filesize','24000000','-A','WM-Synthesis/1.0 (research reference asset retrieval)',
                    url,'-o',str(tmp)],check=True)
        if expected and md5(tmp.read_bytes()).hexdigest()!=expected:raise ValueError('Mismatched download')
        tmp.replace(path)
    data=path.read_bytes()
    if expected and md5(data).hexdigest()!=expected:raise ValueError('Mismatched asset')
    return data


def main():
    info=json.loads((ROOT/'polyhaven-models.json').read_text())
    records={}
    for name in NAMES:
        folder=ROOT/'models'/name
        try:
            choices=json.loads(fetch('https://api.polyhaven.com/files/'+name,ROOT/(name+'.json')))['gltf']
            version=next(v for v in ('1k','2k','4k') if v in choices)
            spec=choices[version]['gltf']
            files={}
            for leaf,item in [('model.gltf',spec),*spec['include'].items()]:
                target=(folder/leaf).resolve()
                if not target.is_relative_to(folder) or not item['url'].startswith('https://dl.polyhaven.org/'):
                    raise ValueError('Unexpected asset path')
                data=fetch(item['url'],target,item['md5'])
                files[leaf]=dict(url=item['url'],sha256=sha256(data).hexdigest(),bytes=len(data))
            records[name]=dict(id=name,authors=info[name]['authors'],source='https://polyhaven.com/a/'+name,
                               license='CC0-1.0',version=version,files=files)
            save_json(ROOT/'models.json',records)
            print('READY',name,version,len(files),flush=True)
        except (StopIteration,OSError,KeyError,ValueError,subprocess.CalledProcessError) as e:
            print('SKIP',name,str(e)[:165],flush=True)
        time.sleep(.7)


if __name__=='__main__':main()
