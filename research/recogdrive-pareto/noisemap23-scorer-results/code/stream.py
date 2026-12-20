"""Score each atomic raw chunk exactly once. Split disjoint chunks across CPU nodes."""
import time,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import expand
score=expand.score
def stream(a,tasks):
    def ready():
        pending=dict(tasks)
        while pending:
            completed=[i for i in pending if (a.folder/f"raw-{i}.npz").exists()]
            if not completed:
                status=a.folder.parent/'eg.status'
                if status.exists() and status.read_text().strip()!='0':
                    raise RuntimeError('generation interrupted')
                time.sleep(3)
            for i in completed:
                yield i,pending.pop(i)
    score(a,ready())
expand.score=stream
if __name__=='__main__':
    expand.main()
