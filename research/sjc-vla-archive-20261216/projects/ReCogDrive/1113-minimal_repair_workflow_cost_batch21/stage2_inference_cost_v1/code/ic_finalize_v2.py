"""Sequential reporting behind independent scientific gates; CPU only."""
from ic_common_v2 import *
import subprocess


def main():
    for name in ['ic_summarize_v2.py','ic_report_v2.py','ic_closeout_v2.py']:
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code'/name)],check=True)


if __name__=='__main__':main()
