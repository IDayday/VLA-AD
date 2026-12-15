"""Freeze cost-only eligibility first; then full-TUNE selection. No retraining."""
from b21_common_v1 import *

PARENT=ROOT.parent

def main():
    budget=ROOT/'BUDGET_REFERENCE_S0_V1.json';b=read(budget)['budget_GPU_hours']
    groups=['B22-SFT-NAT','B22-SFT-BAL','B22-GRPO-NAT','B22-GRPO-BAL']
    # All cost qualifications are saved before this process opens a quality file.
    for group in groups:
        dest=ROOT/'posttraining_S0COST'/group/'QUALIFICATION_V1.json'
        if dest.exists():continue
        old=read(PARENT/'selection'/group/'BUDGET_REPRESENTATIVE_V1.json')['qualification']
        q=read(old['path']);assert sha(old['path'])==old['sha256']
        assert not q['read_TUNE_scores'] and not q['read_TEST_scores']
        points=[];first=None
        for p in q['points']:
            if p['cumulative_construction_GPU_hours']>b:first=p['update']
            points.append(dict(p,eligible=True,first_over_boundary=first is not None))
            if first is not None:break
        assert first is not None,(group,'original cost prefix not long enough')
        save(dest,dict(q,time=stamp(),status='FROZEN_B22_S0COST_FIRST_OVER_PREFIX',
            budget_GPU_hours=b,points=points,first_over_update=first,source_original_costs=old,
            S0_budget_source=ref(budget),no_training_or_evaluation_protocol_change=True))
    sys.path.insert(0,str(PARENT/'code'))
    from b22_budget_delivery_v2 import qualified_rows
    from b22_course_review_v7 import choose
    for group in groups:
        dest=ROOT/'posttraining_S0COST'/group/'SELECTION_V1.json'
        if dest.exists():continue
        q,rows=qualified_rows(group,ref(dest.parent/'QUALIFICATION_V1.json'))
        selected=choose(rows);updated=choose(rows,False)
        for row in [selected,updated]:
            if row.get('weights'):assert sha(row['weights']['path'])==row['weights']['sha256']
        save(dest,dict(status='FROZEN_B22_POSTTRAINING_S0COST_BY_FULL_TUNE',time=stamp(),
            group=group,analysis_id=group+'-S0COST',selected=selected,best_updated=updated,
            qualification=ref(dest.parent/'QUALIFICATION_V1.json'),all_required_TUNE=rows,
            no_TEST_used_for_reselection=True,all_original_training_and_budget_records_preserved=True,
            historical_TEST_already_seen_not_new_blind_test=True))
        print('B22_S0COST_MODEL_FROZEN',group,q['first_over_update'],selected['update'],selected['ePDMS'],flush=True)

if __name__=='__main__':main()
