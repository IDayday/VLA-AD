"""Wait for the existing 16-device renderer and retain node evidence."""
import argparse,subprocess,sys,os,json,time,socket
from pathlib import Path
TASK=Path(__file__).resolve().parents[2]
def main():
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.monitor import progress
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    args,extra=p.parse_known_args()
    args.output.mkdir(exist_ok=True,parents=True)
    info=dict(host=socket.gethostname(),pid=os.getpid(),start=time.time(),devices=os.environ.get('CUDA_VISIBLE_DEVICES'),manifest=str(args.manifest))
    (args.output/'launch.json').write_text(json.dumps(info,indent=2)+'\n')
    progress(0,16,'launch')
    command=['bash','code/run.sh','render_node',str(args.manifest),str(args.output),*extra]
    code=subprocess.call(command,cwd=TASK)
    if code:raise SystemExit(code)
    complete=json.loads((args.output/'complete.json').read_text())
    if complete['status']!='PASS' or complete['cards']!=16:raise ValueError('Not all 16 devices completed')
    progress(16,16,'render_complete')
    print('RENDER_VERIFIED',info['host'],complete['completed'],flush=True)
if __name__=='__main__':main()

