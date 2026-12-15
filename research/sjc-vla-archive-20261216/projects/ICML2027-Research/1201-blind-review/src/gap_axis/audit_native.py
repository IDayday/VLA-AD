"""Offline audit of annotated foreground contact against executed native frames."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from gap_axis import F, PublicCase, direct_sat, read, read_case, write


def audit(input_directory, split):
    manifest = read(input_directory / 'manifest.json')
    entries = [e for e in manifest['cases'] if e['split'] == split]
    if len(entries) != manifest['expected'][split]:
        raise ValueError('Unexpected number of archived cases')
    results, mismatches = Counter(), []
    for entry in entries:
        record = read_case(input_directory, entry)
        case = PublicCase.from_record(record)
        gap = F(record['foreground_boxes'][0][0][0])
        for event in record['native_methods']['exhaustive']['events']:
            w, a = event['w'], event['a']
            contact, margin = direct_sat(case.paths[a], case.displacement[w], case.length, case.width, gap)
            flags = event['step_flags']
            if len(flags) != event['steps'] or len(flags) > len(contact):
                raise ValueError('Native frame flags do not match the archived horizon')
            results['oracle_targets'] += 1
            results['native_frames'] += len(flags)
            results['native_foreground_containing_targets'] += any(flag[0] for flag in flags)
            for t, native in enumerate(flags):
                if bool(native[0]) != bool(contact[t]):
                    mismatches.append(dict(case=record['case'], recording=record['recording'],
                                           world=w, action=a, time_step=t+1, native=native[0],
                                           analytic=int(contact[t]), projected_margin_m=float(margin[t])))
    return dict(split=split, recorded_cases=len(entries), **results, mismatches=mismatches)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', choices=('development','confirmation'), default='confirmation')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = audit(args.data, args.split)
    if args.output:
        write(args.output, report)
    print(json.dumps({**report, 'mismatches': len(report['mismatches'])}))


if __name__ == '__main__':
    main()
