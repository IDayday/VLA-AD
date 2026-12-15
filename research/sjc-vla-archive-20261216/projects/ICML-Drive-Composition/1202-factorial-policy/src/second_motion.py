"""Compare continuous tracked motion from accepted second-family score archives."""
import argparse,gzip,hashlib,json,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import summarize
from v2 import score as v2

def main(folder,out):
    receipt=json.loads((folder/"acceptance.json").read_text())
    if receipt['status']!='accepted':raise RuntimeError(folder)
    out.mkdir(exist_ok=True,parents=True)
    v2.initialize('TEST',out)
    rows=[]
    for p in sorted((folder/"raw").glob("*.pkl.gz")):
        data=p.read_bytes();r=json.loads(p.with_suffix(".json").read_text())
        if hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError(p)
        for rec in pickle.loads(gzip.decompress(data)):
            cell=rec.get('cell',rec.get('arm'))
            if cell not in ('aa','bb','ab','ba','ext_ab','ext_ba','aab','bba','anchored','free_clock','low','rlsmooth','retime','own_phase','own','phase'):continue
            s=np.asarray(rec['ego_simulated_states']);assert s.shape[0]==41
            j=np.diff(s[1:,5])/.1
            rows.append(dict(token=rec['token'],cell=cell,log=rec["log_name"],jerk95=np.quantile(np.abs(j),.95),
                             speed=np.mean(s[1:,3]),distance=np.linalg.norm(np.diff(s[:,:2],axis=0),axis=1).sum()))
    df=pd.DataFrame(rows)
    if df.duplicated(['token','cell']).any() or len(set(df.token))!=receipt.get('scenes',12146):raise ValueError('coverage')
    summary={}
    for col in ('jerk95','speed','distance'):
        tab=df.pivot(index='token',columns='cell',values=col)
        groups=df[df.cell=='bb'].set_index('token').log.reindex(tab.index).str.replace(r"_\d+_\d+$","",regex=True)
        for name in ['ba','ab','ext_ab','ext_ba','aab','bba','anchored','free_clock','rlsmooth','low','retime']:
            if name in tab:tab[name+'_delta']=tab[name]-tab.bb
        summary[col]=summarize(tab,groups)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print({col:{k:round(s[k]['mean'],3) for k in ('bb','anchored','anchored_delta','ba_delta','bba_delta') if k in s} for col,s in summary.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.folder,a.out)
