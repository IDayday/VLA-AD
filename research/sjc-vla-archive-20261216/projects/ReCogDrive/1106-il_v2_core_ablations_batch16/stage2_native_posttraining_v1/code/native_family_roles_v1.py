"""Fix six logical representatives using only full-TUNE, including two allowed corrections."""
from native_common_v1 import *
if __name__=='__main__':
    choices={'S219':['S219'],'S220':['S220'],'S221':['S221','S221_S10'],'S222':['S222','S222_H25'],'S223':['S223'],'S224':['S224']};families=[]
    for family,candidates in choices.items():
        values=[]
        for name in candidates:
            pointer=ROOT/f'selection/{name}/CURRENT_REVIEW.json'
            path=Path(read(pointer)['path']) if pointer.exists() else ROOT/f'selection/{name}/CURVE_REVIEW_V1.json'
            review=read(path);assert review['status']=='FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE' and not review['decision_uses_TEST']
            values.append(dict(candidate=name,TUNE=review['best_updated_TUNE'],selected_segment=review['selected_segment'],review=ref(path)))
        best=max(range(len(values)),key=lambda j:(values[j]['TUNE'],-j));families.append(dict(family=family,representative=values[best]['candidate'],candidates=values,
            representative_acceptance=str(ROOT/f'acceptance/{values[best]["candidate"]}_FULL_ACCEPTANCE_V1.json')))
    save(ROOT/'resources/NATIVE_FAMILY_ROLES_V1.json',dict(status='FROZEN_SIX_NATIVE_LOGICAL_FAMILY_ROLES_BY_FULL_TUNE',families=families,
       training_seed=SEED,no_TEST_files_read=True,ties_prefer_original_recipe=True,both_allowed_recipe_attempts_preserved=True))
    print('SIX_NATIVE_LOGICAL_ROLES_FROZEN_FROM_TUNE_ONLY',flush=True)
