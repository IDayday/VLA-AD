"""Compare v2.2 archive members to mounted NavHard without extracting or mutating it."""
import argparse
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

def digest(stream):
    h = hashlib.sha256()
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk: return h.hexdigest()
        h.update(chunk)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    expected_sha = 'a2e429a01e9a93afd9d1f753ed306f469c094292627467182d35fae9fb2ecad7'
    with args.archive.open('rb') as stream: archive_sha = digest(stream)
    assert archive_sha == expected_sha, 'official archive SHA256 mismatch'
    root = Path('/mnt/navsim/navhard_two_stage')
    allowed = {'synthetic_scene_pickles', 'openscene_meta_datas'}
    result = []
    seen = set()
    with tarfile.open(args.archive, 'r:gz') as archive:
        for entry in archive:
            if not entry.isfile(): continue
            parts = PurePosixPath(entry.name).parts
            matches = [i for i, x in enumerate(parts) if x in allowed]
            if len(matches) != 1 or len(parts) != matches[0] + 2: continue
            folder, name = parts[-2:]
            if name in ('.', '..') or not name.endswith('.pkl'): continue
            key = (folder, name)
            assert key not in seen, f'duplicate archive member {key}'
            seen.add(key)
            path = root/folder/name
            stream = archive.extractfile(entry)
            assert stream is not None
            upstream = digest(stream)
            local = None
            if path.is_file():
                with path.open('rb') as file: local = digest(file)
            result.append({'folder': folder, 'filename': name, 'official_sha256': upstream,
                           'local_sha256': local, 'equal': local == upstream})
    assert result and any(x['folder'] == 'synthetic_scene_pickles' for x in result)
    summaries = {}
    for folder in sorted(allowed):
        members = [x for x in result if x['folder'] == folder]
        local_names = {p.name for p in (root/folder).glob('*.pkl')}
        official_names = {x['filename'] for x in members}
        summaries[folder] = {'official_members': len(members), 'equal': sum(x['equal'] for x in members),
                             'different': sum(x['local_sha256'] is not None and not x['equal'] for x in members),
                             'missing_local': sum(x['local_sha256'] is None for x in members),
                             'extra_local': len(local_names-official_names)}
    report = {'status':'passed', 'archive': str(args.archive.resolve()), 'archive_sha256': archive_sha,
              'local_root': str(root), 'summary': summaries, 'members': result,
              'note':'Byte equality establishes identity to this v2.2 archive only for compared files; sensor pixels and original test logs are separate assets.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output: json.dump(report, output, indent=2); output.write('\n')
    print(json.dumps({'status': report['status'], 'summary': summaries}), flush=True)

if __name__ == '__main__': main()
