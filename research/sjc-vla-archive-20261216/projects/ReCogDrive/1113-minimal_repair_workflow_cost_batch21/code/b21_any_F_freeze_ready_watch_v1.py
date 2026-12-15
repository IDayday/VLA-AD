"""A shared input task may proceed after either independently frozen F; no TEST labels."""
from b21_common_v1 import *


if __name__=='__main__':
    folder=ROOT/'resources/first_F_freeze_watch_v1';folder.mkdir(parents=True,exist_ok=True)
    while True:
        for group in ['G1_FULL_REFERENCE','G2_INITIAL_ONLY']:
            path=ROOT/group/'workflow_v1/F_FROZEN_SELECTION.json'
            if not path.exists():continue
            proof=read(path)
            assert proof['status']=='FROZEN_B21_F_BY_COMPLETE_TUNE_ONLY' and proof['all_curves_complete'] and proof['uses_TEST'] is False
            save(ROOT/'resources/FIRST_VALID_F_FREEZE_V1.json',dict(status='PASS_ONE_B21_F_FROZEN_BY_ALL_TUNE',time=stamp(),
                group=group,source=ref(path),shared_TEST_images_may_now_be_prepared=True,no_other_group_TEST_read_authorized_by_this_marker=True))
            print('B21_SHARED_FINAL_INPUTS_FIRST_VALID_FREEZE',group,flush=True);exit(0)
        save(folder/'LIVE.json',dict(status='WAITING_ANY_COMPLETE_TUNE_FREEZE',time=stamp(),pid=os.getpid()),replace=True)
        time.sleep(60)
