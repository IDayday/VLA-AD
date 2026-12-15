"""Run the unchanged 16-card scheduler with a checkpoint-aware rank entry."""
import subprocess
import render_node
native=subprocess.Popen
def spawn(command,*args,**kwargs):
    if isinstance(command,list) and command[:3]==['bash','code/run.sh','render_shard']:
        command=['bash','code/phase3/resume_rank.sh',*command[3:]]
    return native(command,*args,**kwargs)
subprocess.Popen=spawn
if __name__=='__main__':render_node.main()

