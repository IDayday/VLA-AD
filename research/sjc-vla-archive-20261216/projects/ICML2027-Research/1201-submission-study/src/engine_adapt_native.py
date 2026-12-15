"""Bind original native candidates to frozen nuPlan anchors."""
import argparse
import hashlib
import json
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--manifest', type=Path, required=True)
parser.add_argument('--infer', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--trajectory', choices=['submitted_trajectory', 'native_trajectory'], required=True)
parser.add_argument('--ids', type=int, nargs='+')
args = parser.parse_args()
manifest = json.loads(args.manifest.read_text())
with args.out.open('x') as out:
    for entry in manifest['scenarios']:
        filename = args.infer / f'{entry["token"]}.json'
        source = filename.read_bytes()
        donor = json.loads(source)
        if donor['token'] != entry['token'] or donor['recording'] != entry['recording']:
            raise ValueError(f'Candidate anchor does not match manifest {filename}')
        sample_period = 0.1 if args.trajectory == 'native_trajectory' else 0.5
        candidates = []
        for original in donor['actions']:
            if args.ids and original['candidate_index'] not in args.ids:
                continue
            selection = original[args.trajectory]
            candidates.append({**original, 'submitted_trajectory': selection,
                               'times_s': [round(sample_period * i, 6) for i in range(1, len(selection) + 1)]})
        if not candidates or (args.ids and len(candidates) != len(set(args.ids))):
            raise ValueError(f'Missing specified candidate indices {filename}')
        result = dict(token=entry['token'], recording=entry['recording'], timestamp_us=entry['timestamp_us'],
                      native_source_path=str(filename), sha256=hashlib.sha256(source).hexdigest(),
                      used_field=args.trajectory, actions=candidates)
        out.write(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
