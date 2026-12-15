"""Quantify paired source-only headroom without training or changing sampled identities."""

import argparse
import numpy as np

from causal_interpolation_audit import interval
from gtrs_teacher_source import read,write
from offset_native_expanded import BANK,BASE,ROOT,ROSTER,ROLES,read_role,signed,src


def read_labels(role, kind, roster):
    values = {}
    for part, expected in roster.items():
        f = ROOT/role/part/kind/'complete.json'
        cohort = read(f)
        with np.load(signed(cohort['actual_label_array']), allow_pickle=False) as received:
            valid = received['available']
            indices = received['source_index']
            if indices.tolist() != expected or set(values).intersection(indices.tolist()):
                raise ValueError(f'{role}/{part} changed sealed membership')
            values.update({int(i): s[:, 0] for i, s in zip(indices[valid], received['labels'][valid], strict=True)})
    return values


def measured(data, recordings, target=None):
    baseline=data[:,BANK.index(BASE)]
    best=data.max(1)
    gaps=100*(best-baseline)
    columns={name:100*(data[:,i]-baseline) for i,name in enumerate(BANK)}
    bad=None
    if target is not None:
        selection=target.argmax(1)
        what=100*(best-data[np.arange(len(data)),selection])
        bad={'fixed_first_on_ties_changed':int(np.sum(selection!=np.argmax(data,axis=1))),
             'physical_wrong_parent_selector_regret':interval(what,recordings),'regret_over_3pts':int((what>3).sum())}
    return {'paired_rows':len(data),'exact_original_recording_groups':len(set(recordings)),
            'means_IDM_noEC_pp':dict(zip(BANK,(100*data.mean(0)).tolist(),strict=True)),
            'best_possible_vs_six_BC_hard_pp':interval(gaps,recordings),
            'gain_over_3pts':int((gaps>3).sum()),'all_menu_members_within_0_1pts':int((100*(best-data.min(1))<=.1+1e-12).sum()),
            'fixed_comparisons':{n:interval(x,recordings) for n,x in columns.items()},
            'wrong_state_if_formally_completed':bad}


def evaluate(mode, extent='early'):
    lock=read(ROSTER)
    certificate = ROOT/f'{extent}-{mode}-complete.json'
    completed = read(certificate)
    result={}
    for role in ROLES:
        raw=read_role(role)
        entry=lock['full'][role]
        roster = entry['stages'] if extent == 'full' else {'early': entry['stages']['early']}
        original = read_labels(role, 'true', roster)
        wrong = read_labels(role, 'wrong', roster) if mode == 'matched' else None
        use = [i for part in roster.values() for i in part if i in original and (wrong is None or i in wrong)]
        if extent == 'full' and mode == 'matched' and len(use) != completed['valid_pair_counts'][role]:
            raise ValueError(f'{role} coverage differs from the native matched audit')
        if not use:
            raise ValueError('No valid actual source results for this label mode')
        performance=np.stack([original[j] for j in use])
        groups=np.asarray([raw[j]['recording'] for j in use])
        retargeted=np.stack([wrong[j] for j in use]) if wrong is not None else None
        result[role]={f'all_{extent}':measured(performance,groups,retargeted)}
        if extent == 'full':
            early = set(entry['stages']['early'])
            mask = np.asarray([i not in early for i in use])
            result[role]['unseen_initial_sample_tail'] = measured(
                performance[mask], groups[mask], retargeted[mask] if retargeted is not None else None)
        if role=='fit':
            for key in ('fixed_representative','geometry_disagreement'):
                selected=set(entry['selection'][key])
                mask=np.asarray([i in selected for i in use])
                result[role][key]=measured(performance[mask],groups[mask],retargeted[mask] if retargeted is not None else None)
    file=ROOT/f'{extent}-{mode}-opportunity.json'
    write(file,{'mode':mode,'source_only_same_three_commands':True,'joint_mode_receipt':src.bind(certificate),
      'scores_never_used_to_define_source_sample':True,'recording_level_paired_CI':result,
      'interpretation':'Oracle chooses with observed native labels. It is separate from the learned causal selector.'})
    for role,item in result.items():
        core = item[f'all_{extent}']
        print(role, core['best_possible_vs_six_BC_hard_pp'], core['gain_over_3pts'],
              core['wrong_state_if_formally_completed'], flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('true','matched'))
    p.add_argument('--extent', choices=('early','full'), default='early')
    args = p.parse_args()
    evaluate(args.mode, args.extent)
