"""Finish one public asset in bounded, verified HTTP byte ranges."""
import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    item = json.loads(args.manifest.read_text())['assets'][0]
    dest = (root / item['destination']).resolve()
    assert root in dest.parents
    partial = dest.with_name(dest.name + '.part')
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'CPU_only': True, 'GPU_hours': 0, 'ranges': [],
              'source_manifest': str(args.manifest.resolve()), 'destination': str(dest),
              'scope': 'Pinned public asset download only; not renderer or quality qualification.'}
    start = time.monotonic()
    try:
        assert not dest.exists() and partial.is_file()
        initial_bytes = partial.stat().st_size
        report['resumed_at_bytes'] = initial_bytes
        assert 0 < initial_bytes < item['size']
        while partial.stat().st_size < item['size']:
            lo = partial.stat().st_size
            hi = min(lo + 5 * 1024**2, item['size']) - 1
            chunk = args.output / f'{lo}-{hi}.chunk'
            header = args.output / f'{lo}-{hi}.headers'
            # Fixed-revision content. A query variation avoids a cached
            # redirect whose signed range could belong to a previous request.
            url = item['url'] + f'?download=true&range_start={lo}'
            subprocess.run(['curl', '--http1.1', '--fail', '--location', '--silent', '--show-error',
                            '--connect-timeout', '20', '--max-time', '120',
                            '--range', f'{lo}-{hi}', '--max-filesize', str(hi-lo+1),
                            '--dump-header', str(header), '--output', str(chunk), url], check=True)
            fields = re.findall(r'(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$', header.read_text())
            assert fields and tuple(map(int, fields[-1])) == (lo, hi, item['size'])
            assert chunk.stat().st_size == hi - lo + 1
            with partial.open('ab') as stream:
                stream.write(chunk.read_bytes())
            report['ranges'].append({'lo': lo, 'hi': hi, 'bytes': hi-lo+1, 'verified_content_range': True})
            chunk.unlink()
            print(json.dumps({'completed_bytes': partial.stat().st_size, 'total_bytes': item['size']}), flush=True)
        actual = hashlib.sha256(partial.read_bytes()).hexdigest()
        assert actual == item['sha256'] and partial.stat().st_size == item['size']
        partial.rename(dest)
        report.update(status='complete', actual_sha256=actual, actual_size=dest.stat().st_size)
        dest.with_name(dest.name + '.download.json').write_text(json.dumps({**item, 'state':'complete',
            'actual_sha256':actual, 'actual_size':dest.stat().st_size, 'range_recovery':str(args.output.resolve())}, indent=2)+'\n')
    except Exception as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        report['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
