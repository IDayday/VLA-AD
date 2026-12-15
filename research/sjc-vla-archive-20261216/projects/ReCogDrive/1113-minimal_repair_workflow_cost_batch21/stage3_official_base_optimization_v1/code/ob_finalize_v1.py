"""CPU-only ordered finalization after the independent scientific gates."""
from ob_common_v1 import *
import subprocess


def main():
 for number,name in enumerate(['ob_costs_v1.py','ob_summary_v1.py','ob_report_v1.py','ob_closeout_v1.py']):
  progress(number,4,name);subprocess.run([sys.executable,'-u','-B',str(ROOT/'code'/name)],check=True)
 progress(4,4,'all_phase_three_evidence_and_report_delivered')


if __name__=='__main__':main()
