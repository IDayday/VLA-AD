from catalog import ROOT,write
import json, subprocess,concurrent.futures
from pathlib import Path
def check(r):
    folder=r['path'].rsplit('/',1)[0]
    url="https://www.modelscope.cn/api/v1/datasets/OpenDriveLab/WorldEngine/repo/tree?Revision=master&Root="+folder+"&PageNumber=1&PageSize=200"
    p=subprocess.run(['/mnt/workspace/curl_local/bin/curl','-q','-fsSL','--retry','2','--max-time','35',url],capture_output=True)
    if p.returncode:return (folder,p.returncode),[]
    data=json.loads(p.stdout)['Data']['Files']
    matched=[f for f in data if f['Path']==r['path'] and f['Sha256']==r['sha256'] and f['Size']==r['size']]
    return (folder,len(matched)),matched
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        out=[]
        for a,items in pool.map(check,[r for r in json.loads((ROOT/'receipts/selected.json').read_text()) if r['path'].endswith('.pkl')]):
            print(a,flush=True);out+=items
    write(ROOT/'receipts/modelscope-scenarios.json',dict(Data=dict(Files=out)))
