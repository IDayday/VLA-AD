"""Serial DSW checks, with immediate promotion and frozen scripts afterward."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    for smoke,dispatch,label in [
        ('prefix_F_DSW_v1.py','dispatch_prefix3_v1.py','S212'),
        ('repeat_A_DSW_v1.py','dispatch_ready_repeats_v1.py','S209')]:
        with (ROOT/'logs'/(label+'_F_or_A_DSW_v1.log')).open('x') as log:
            subprocess.run([sys.executable,'-u','-B',ROOT/'code'/smoke],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,'-u','-B',ROOT/'code'/dispatch],check=True)
        print('DSW_ACCEPTED_AND_PROMOTED',label,flush=True)


if __name__=='__main__':main()
