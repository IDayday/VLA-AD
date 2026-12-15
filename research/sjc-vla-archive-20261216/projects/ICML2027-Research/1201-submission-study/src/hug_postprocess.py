"""Assemble predeclared HUGSIM results and independent stronger-prior replays."""
from pathlib import Path
import subprocess
import sys
from study_common import TASK


if __name__=="__main__":
    for script,*args in (("hug_choice.py","replay","--split","confirmation"),
                         ("hug_audit.py","cases","--split","confirmation"),
                         ("hug_audit.py","summary","--split","confirmation"),
                         ("hug_prior.py","train"),("hug_prior.py","test")):
        subprocess.run([sys.executable,"-B",str(TASK/"src"/script),*args],cwd=TASK,check=True)
