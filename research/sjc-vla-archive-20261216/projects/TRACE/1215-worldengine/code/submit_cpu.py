import sys,json,subprocess
from pathlib import Path
from catalog import ROOT,write
from nodes import live,approved
def submit(name,group,cpus,mem,args,code,timeout,priority=500):
    hosts=list(live())
    assert hosts and all(i['job'] in approved for i in hosts)
    cwd='{workspace}/TRACE/1215-worldengine'
    parts=['code/pool_gate.py','code/netcheck.py','code/nodes.py','code/catalog.py',*code]
    cmd=[str(ROOT.parents[1]/'compute-pool/bin/pool'),'submit','--id',name,'--group',group,'--gpus','0','--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),'--label','mode=production','--timeout-seconds',str(timeout),'--cwd',cwd]
    for path in parts:cmd+=['--code',cwd+'/'+path]
    cmd+=['--','/usr/local/bin/python3','-u','-B',cwd+'/code/pool_gate.py',*args]
    d=json.loads(subprocess.check_output(cmd,text=True))
    write(ROOT/'receipts/submissions'/(name+'.json'),d)
    print(d['id'],d['resources'],flush=True)
def build(sha,suffix='v1'):
    receipt=json.loads((ROOT/f'receipts/extracted/{sha}.json').read_text())
    f=receipt['source']; assert receipt['verified'] and '/assets/part' in f
    name='trace-we1215-'+f.split('/')[3]+'-'+Path(f).name.split('.')[0]+'-'+suffix
    submit(name,'trace-we1215-convert',10,72,['build',sha,'--workers','10'],['code/build.sh','code/build_part.py','stage/tools/convert.py','stage/tools/nuplan_frame.py'],10800)
if __name__=='__main__':build(*sys.argv[1:])
