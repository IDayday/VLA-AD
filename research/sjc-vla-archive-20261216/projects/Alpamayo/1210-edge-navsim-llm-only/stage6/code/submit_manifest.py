"""Submit immutable public-pool commands from the node's actual mount namespace."""
import json,subprocess,sys
from pathlib import Path
p=Path(sys.argv[1]);m=json.loads(p.read_text());results=[]
for row in m['tasks']:
 task=Path(m['pool'])/'tasks'/(row['id']+'.json')
 if task.exists():out=json.loads(task.read_text())
 else:out=json.loads(subprocess.check_output(row['argv'],text=True))
 results.append(out)
 m['results']=results
 Path(m['receipt']).write_text(json.dumps(m,indent=2)+'\n')
 print('SUBMITTED',row['id'],flush=True)
