from pathlib import Path
import os,sys,subprocess,time,json,fcntl,errno
from catalog import ROOT,write
from fetch import ok,rows
from nodes import live,approved,base
def main():
    lock=open('work/packs.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            remaining=0
            for r in rows:
                if not r['path'].endswith('.pkl'):continue
                section,subset=r['path'].split('/')[-3:-1]
                path=ROOT/'receipts/packs'/(section+'--'+subset+'.json')
                if path.exists():continue
                remaining+=1
                if not ok(r):continue
                name='trace-we1215-pkl-'+r['sha256'][:12]
                receipt=base/'results'/(name+'.json')
                if receipt.is_file():
                    fin=json.loads(receipt.read_text());print(name,fin['status'],flush=True)
                    if fin['status']!='COMPLETE':
                        write(ROOT/'receipts/faults'/(name+'.json'),dict(task=name,source=r['path'],status=fin['status']))
                    continue
                if (base/'tasks'/(name+'.json')).is_file():continue
                hosts=list(live())
                if not hosts or not all(x['job'] in approved for x in hosts):continue
                cwd='{workspace}/TRACE/1215-worldengine'
                mem=max(32,int(16+7*r['size']/1e9))
                cmd=[str(ROOT.parents[1]/'compute-pool/bin/pool'),'submit','--id',name,'--group','trace-we1215-packs','--gpus','0','--cpus','2','--mem-gb',str(mem),'--priority','625','--label','mode=production','--timeout-seconds','1800','--cwd',cwd]
                for code in ('pack_cpu','catalog_pack','netcheck','fetch','nodes','catalog'):cmd+=['--code',cwd+'/code/'+code+'.py']
                cmd+=['--','/usr/local/bin/python3','-u','-B',cwd+'/code/pack_cpu.py',r['sha256']]
                details=json.loads(subprocess.check_output(cmd,text=True));write(ROOT/'receipts/submissions'/(name+'.json'),details)
                print(name,'submitted',mem,flush=True)
            if not remaining:break
            time.sleep(60)
        except OSError as e:
            if e.errno not in (errno.ESTALE,errno.EIO,errno.EAGAIN,errno.ETIMEDOUT):raise
            time.sleep(15)
    print('Pack indexes available',flush=True)
if __name__=='__main__':main()
