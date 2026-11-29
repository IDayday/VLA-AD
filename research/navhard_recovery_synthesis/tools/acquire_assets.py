"""Fetch an explicit asset manifest without executing any downloaded content."""
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads(Path(sys.argv[1]).read_text())

def acquire(item):
    dest = (root / item['destination']).resolve()
    if root not in dest.parents:
        raise ValueError('Asset destination must remain inside this research directory')
    dest.parent.mkdir(parents=True, exist_ok=True)
    status = dest.with_name(dest.name + '.download.json')
    record = dict(item, started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), state='running')
    status.write_text(json.dumps(record, indent=2))
    try:
        if not dest.exists():
            part = dest.with_name(dest.name + '.part')
            subprocess.run(['curl', '--http1.1', '--fail', '--location', '--retry', '3', '--retry-all-errors', '--retry-delay', '3',
                            '--connect-timeout', '30', '--max-time', '1800', '--silent', '--show-error',
                            '--continue-at', '-', '--output', str(part), item['url']], check=True)
            if item.get('size') is not None and part.stat().st_size != item['size']:
                raise ValueError(f"Size mismatch: {part.stat().st_size} != {item['size']}")
        else:
            part = dest
        digest = hashlib.sha256()
        with part.open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(block)
        actual_hash = digest.hexdigest()
        if item.get('sha256') and actual_hash != item['sha256']:
            raise ValueError('SHA256 mismatch')
        if part != dest:
            part.rename(dest)
        record.update(state='complete', actual_size=dest.stat().st_size, actual_sha256=actual_hash)
    except Exception as error:
        record.update(state='failed', error=str(error))
    record['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    status.write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)
    return record

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    records = list(pool.map(acquire, manifest['assets']))
sys.exit(0 if all(x['state'] == 'complete' for x in records) else 1)
