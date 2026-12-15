"""Allow only low-priority feedback preparation in mainline dependency gaps."""
from b13_common import *


def main():
    check_code()
    base=ROOT/'stage4_il_v1_clean/engineering_batch_feedback_v1'
    assert read(base/'ROOT_REVIEW.json')['status']=='PASS_B13_IL_BATCHED_FEEDBACK_ENGINEERING_REVIEW'
    build=read(base/'CODE_BUILD.json');code=base/'code'
    assert all(sha(code/k)==v for k,v in build['files'].items())
    sys.path.insert(0,str(code))
    import b13_il_v1_clean_library as library
    assert Path(library.__file__).resolve().parent==code
    original=library.submit
    def background_submit(ident,script,args=(),gpu=0,cpu=16,needs=(),priority=100):
        return original(ident,script,args,gpu=gpu,cpu=cpu,
            needs=list(needs)+[need(base/'ROOT_REVIEW.json','PASS_B13_IL_BATCHED_FEEDBACK_ENGINEERING_REVIEW')],
            priority=max(130,priority))
    library.submit=background_submit
    library.dispatch()
    atomic(base/'GAP_PREPARATION_DISPATCH.json',dict(status='DISPATCHED_B13_ONLY_LOW_PRIORITY_IL_FEEDBACK_PREPARATION',time=stamp(),
        all_children_priority_at_least130=True,no_formal_A_or_FH_started=True,
        selection_training_still_waits_main_multi_and_light_completion=True,
        reason='Use otherwise idle nodes while four large-K trainings remain in flight; preserve higher-priority mainline and selector tasks.'),True)


if __name__=='__main__':
    main()
