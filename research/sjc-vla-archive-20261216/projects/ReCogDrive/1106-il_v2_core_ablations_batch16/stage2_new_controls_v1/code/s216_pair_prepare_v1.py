"""Small CPU dependency stage: use only the now-complete current-IL feedback."""
from s216_pair_worker_v1 import *
if __name__=='__main__':
    assert read(ROOT/'resources/S216_PAIRING_DSW_ACCEPTANCE_V1.json')['status'].startswith('PASS')
    assert read(ROOT/'synthetic_feedback_v1/enterprise/COMPLETE.json')['status']=='READY_FULL_CURRENT_IL_SYNTHETIC_OFFICIAL_COMPONENT_LABELS'
    prepare('formal');prepare('real16')
