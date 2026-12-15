"""Only the node-local parent reports global progress; child totals may differ."""
from b21_common_v1 import *

def monitor(children,folder,total,phase):
    observed={rank:0 for _,_,rank in children};last=-1
    while any(child.poll() is None for child,_,_ in children):
        for _,_,rank in children:
            root=folder/f'workers/rank{rank:03d}'
            if not root.exists() and (folder/f'rank{rank:03d}').exists():root=folder/f'rank{rank:03d}'
            final=root/'COMPLETE.json';live=root/'LIVE.json'
            try:
                if final.exists():
                    d=read(final);count=d.get('scenes',len(d.get('indices',[])))
                elif live.exists():count=read(live)['done']
                else:continue
                observed[rank]=max(observed[rank],int(count))
            except (OSError,ValueError,KeyError):continue
        value=sum(observed.values());assert 0<=value<=total,(value,total)
        if value>last:progress(value,total,phase);last=value
        time.sleep(10)
