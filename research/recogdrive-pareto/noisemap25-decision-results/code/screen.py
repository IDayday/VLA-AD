"""Implement the prespecified budget rule, using point estimates only."""
from pathlib import Path
import sys,json
arms=['direct','utility','both','blind']
def screen(doc):
    v=doc['levels']
    return [a for a in arms if v[a]['S'][0]>v['Dense4096']['S'][0] or
            v[a]['joint_oracle'][0]-v['flat']['joint_oracle'][0]>=.5]
if __name__=='__main__':
    doc=json.loads(Path(sys.argv[1]).read_bytes())
    print('continue' if screen(doc) else 'stop')
