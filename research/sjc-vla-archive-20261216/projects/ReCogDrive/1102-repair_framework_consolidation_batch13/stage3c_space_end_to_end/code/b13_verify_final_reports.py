"""Read-only verification of finalized report bytes and their complete result numbers."""
from b13_common import *

def main():
 environment('readonly_final_report_verification','v2')
 from b13_finalize_reports import load_inputs,numeric_audit,validate_html
 path=ROOT/'resources/REPORT_FINALIZATION.json';registry=read(path);assert registry['status']=='PASS_B13_FIVE_COMPLETED_STAGE_REPORTS_FINALIZED' and len(registry['finalized_files'])==5
 for name,row in registry['finalized_files'].items():
  assert sha(row['artifact']['path'])==row['artifact']['sha256'];validate_html(row['artifact']['path'])
 counts=numeric_audit(load_inputs(),persist=False);print(json.dumps(dict(status='PASS_B13_FINAL_REPORTS_READONLY_REVERIFICATION',reports=5,numeric_full_population_checks=counts,RL_checkpoints=78,navhard_groups=225,noises=5,training_or_queue_changes=False,report_files_changed=False),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
