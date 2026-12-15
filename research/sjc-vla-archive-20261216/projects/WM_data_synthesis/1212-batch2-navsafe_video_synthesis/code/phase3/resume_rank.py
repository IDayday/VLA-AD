"""Complete an interrupted episode in its original path and reuse every committed camera."""
from pathlib import Path
import sys
import render_episode,render_shard
from common import read

native=render_episode.run_episode
def route(episode,output,seed,steps,infer):
    previous=episode.get('resume_run')
    if not previous:return native(episode,output,seed,steps,infer)
    old=Path(previous)
    state=read(old/'pause/state.json')
    if state['status']!='PAUSED_GROUP_EMPTY':raise ValueError('Old task is not fully stopped')
    if not read(old/'pause/continuation.json')['sample_ids'].count(episode['sample_id'])==1:
        raise ValueError('Partial episode was not reserved exactly once')
    native(episode,old/'rendered',seed,steps,infer)
    key=episode['sample_id']
    output.mkdir(exist_ok=True,parents=True)
    for row in episode['cameras']:
        for suffix in ['', '.json','.mp4']:
            source=old/'rendered'/(row['sample_id']+suffix)
            target=output/source.name
            if not target.is_symlink():target.symlink_to(source.resolve(strict=True))
            if not target.samefile(source):raise ValueError('Unexpected resumed output '+str(target))
    target=output.parent/'episodes'/key
    target.parent.mkdir(exist_ok=True)
    source=old/'episodes'/key
    if not target.is_symlink():target.symlink_to(source.resolve(strict=True))
    if not target.samefile(source):raise ValueError('Unexpected resumed episode proof')
    print('RESUMED_EPISODE',key,flush=True)

render_episode.run_episode=route
if __name__=='__main__':render_shard.main()

