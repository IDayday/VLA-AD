"""Clarify legacy IL-named text fields without rewriting original numerical receipts."""
from b19_common import *
import argparse

def main(branch):
    root=branch_root(branch);full=read(root/'acceptance/FULL_RESULTS_V1.json');cfg=read(full['config']['path'])
    base=read(root/'base/COMPLETE.json');assert base['language_updated'] and not base['original_VLM_unchanged']
    assert full['Base']==ref(root/'base/COMPLETE.json') and cfg['native_head_source']==str(root/'base/COMPLETE.json')
    folder=root/'workflow/scorers'/cfg['name']/'formal';initial=read(folder/'INITIALIZATION.json');final=read(folder/'COMPLETE.json')
    assert initial['IL_feedback']==ref(cfg['feedback'])
    assert initial['behavior_prediction']==ref(root/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json')
    feedback=read(cfg['feedback']);assert feedback['source_library']==ref(root/'library/COMPLETE.json')
    source=read(root/'base/SOURCE_SELECTION_V1.json')['chosen'];assert base['source_language_actor']==source['weights']
    assert read(root/'acceptance/A3_FACTORY_DSW_V1.json')['all_head_state_matches_new_Base']
    save(root/'acceptance/METADATA_SCOPE_V1.json',dict(status='PASS_B19_S2_ACTUAL_BASE_SCOPE_AND_LEGACY_LABEL_EXPLANATION',branch=branch,
        source_base=ref(root/'base/COMPLETE.json'),scorer_initialization=ref(folder/'INITIALIZATION.json'),
        scorer_complete=ref(folder/'COMPLETE.json'),actual_feedback=ref(cfg['feedback']),
        legacy_fields=[dict(field='COMPLETE.original_IL_G_frozen',original_value=final.get('original_IL_G_frozen'),
            meaning='The own declared posttrained Base G is frozen during repair. This does not assert its weights equal official IL.'),
            dict(field='INITIALIZATION.ranking text fixed IL Base neighbours',meaning='IL is the historical variable name; runtime IL context is this route baseline_context with its own complete actual policy raw states.')],
        current_language_projection_and_head_sources_verified=True,no_original_receipt_or_numerical_array_changes=True,time=stamp()))
    print('B19_S2_METADATA_SCOPE_PASS',branch,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
