"""Automatically sample two complete cases per node for assembly and CPU training decoding."""
import argparse,hashlib,subprocess
from common import *
from batch_edits import freeze,collect
DEST=ROOT/'dlc-run/window-20261214'
def main():
    plan=read(DEST/'plan.json');root=DEST/'early-check';root.mkdir(exist_ok=True)
    nodes=[]
    for index,node in enumerate(plan['nodes']):
        run=Path(node['run'])
        rows=[e for e in lines(node['manifest']) if (run/'episodes'/e['sample_id']/'complete.json').is_file()
              and all((run/'rendered'/(c['sample_id']+'.json')).is_file() for c in e['cameras'])]
        rows.sort(key=lambda e:hashlib.sha256(e['sample_id'].encode()).hexdigest())
        if len(rows)<2:raise ValueError('Two complete early samples are not available on '+node['target_job'])
        first=rows[0];code=first['sample_id'].split('-')[:2]
        second=next((e for e in rows[1:] if e['sample_id'].split('-')[:2]!=code),rows[1])
        selection=[first,second];file=root/f'node-{index:03d}.jsonl';freeze(file,selection)
        nodes.append(dict(node,manifest=str(file),sha256=digest(file),episodes=2,cameras=sum(len(e['cameras']) for e in selection)))
    save_json(root/'plan.json',dict(plan,nodes=nodes,episodes=6,cameras=sum(n['cameras'] for n in nodes)))
    collect(argparse.Namespace(plan=root/'plan.json',package=True,workers=2))
    subprocess.run(['bash','code/run.sh','phase3/semantic_check',str(root/'labels.json'),str(root/'collected'),
        str(root/'semantic.json'),'--threads','4'],cwd=TASK,check=True)
    save_json(root/'receipt.json',dict(status='TECHNICAL_CHECKS_PASS',samples=6,loader=read(root/'loader.json')['status'],
        semantic=read(root/'semantic.json')['counts'],scope='Six-case CPU assembly and original nCoC decoder; content retrieval is triage, not a final visual pass',trained=False))
    print('WINDOW_EARLY_CHECK_COMPLETE',flush=True)
if __name__=='__main__':main()
