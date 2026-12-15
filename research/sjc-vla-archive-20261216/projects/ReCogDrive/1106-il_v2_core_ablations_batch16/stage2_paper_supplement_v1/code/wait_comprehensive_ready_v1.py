"""Wait for real scientific outputs, then build the report for human visual QA."""
from pathlib import Path
import subprocess
import sys
import time
from comprehensive_data_v1 import load,ROOT

def main():
    while True:
        evidence=load()
        if not evidence['missing']:break
        time.sleep(60)
    subprocess.run([sys.executable,'-u','-B',ROOT/'code/build_comprehensive_v1.py','--strict'],check=True)
    print('COMPREHENSIVE_ALL_EXPERIMENTS_ACCEPTED_REPORT_READY_FOR_ACTUAL_VISUAL_REVIEW',flush=True)

if __name__=='__main__':main()
