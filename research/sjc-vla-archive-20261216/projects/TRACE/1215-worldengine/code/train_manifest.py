"""List remaining complete archives by part number, from the OSS end."""
import csv,json,os,re,hashlib,urllib.parse
from pathlib import Path
from catalog import ROOT,META,write
from budget import train,ceiling
BASE=ROOT/'receipts'
def number(r):
    return int(re.fullmatch(r'part(\d{3})\.tar\.gz',Path(r['path']).name)[1])
def export(entries,dst):
    tmp=dst.with_suffix(f'.csv.{os.getpid()}.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['file','size_bytes','sha256','path','url','mirror_url'])
        for r in entries:
            url='https://huggingface.co/datasets/OpenDriveLab/WorldEngine/resolve/'+META['sha']+'/'+r['path']
            mirror='https://www.modelscope.cn/api/v1/datasets/OpenDriveLab/WorldEngine/repo?Revision=master&FilePath='+r['path']
            writer.writerow([Path(r['path']).name,r['size'],r['sha256'],r['path'],url,mirror])
    tmp.replace(dst)
def emit():
    files=json.loads((BASE/'selected.json').read_text())
    parts=sorted((r for r in files if train(r)),key=number)
    assert [number(r) for r in parts]==list(range(1,130))
    missing=[r for r in parts if not (BASE/'downloads'/(r['sha256']+'.json')).exists()]
    export(missing,BASE/'navtrain-oss-pending.csv')
    return dict(pending=len(missing),bytes=sum(r['size'] for r in missing))
if __name__=='__main__':print(emit())
