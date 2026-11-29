"""Bounded HTTP-range download with source-size and SHA256 verification."""
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 8 * 1024 * 1024

def timestamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(CHUNK), b''):
            value.update(data)
    return value.hexdigest()

def download(item):
    dest = (ROOT / item['destination']).resolve()
    if ROOT not in dest.parents:
        raise ValueError('Destination outside research root')
    dest.parent.mkdir(parents=True, exist_ok=True)
    status_path = dest.with_name(dest.name + '.download.json')
    status = dict(item, started_utc=timestamp(), state='running', transport='4-bounded-HTTP-range-workers')
    status_path.write_text(json.dumps(status, indent=2))
    try:
        if not dest.exists():
            size = int(item['size'])
            parts = dest.with_name(dest.name + '.chunks')
            parts.mkdir(exist_ok=True)
            legacy = dest.with_name(dest.name + '.part')
            def fetch(number):
                start = number * CHUNK
                end = min(size, start + CHUNK) - 1
                expected = end - start + 1
                path = parts / f'{number:06d}'
                if path.exists() and path.stat().st_size == expected:
                    return number
                if legacy.exists() and legacy.stat().st_size > end:
                    with legacy.open('rb') as src:
                        src.seek(start)
                        path.write_bytes(src.read(expected))
                    return number
                for attempt in range(10):
                    try:
                        separator = '&' if '?' in item['url'] else '?'
                        url = item['url'] + separator + f'download=true&research_chunk={number}'
                        with requests.get(url, headers={'Range': f'bytes={start}-{end}'},
                                          stream=True, timeout=(20, 90)) as response:
                            response.raise_for_status()
                            if response.status_code == 206:
                                if response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                                    raise ValueError('Incorrect HTTP Content-Range')
                            elif not (start == 0 and expected == size and response.status_code == 200):
                                raise ValueError('Server ignored HTTP byte range')
                            temporary = path.with_suffix('.tmp')
                            count = 0
                            with temporary.open('wb') as out:
                                for data in response.iter_content(1024 * 1024):
                                    count += len(data)
                                    if count > expected:
                                        raise ValueError('Range exceeded expected size')
                                    out.write(data)
                            if count != expected:
                                raise ValueError('Incomplete range')
                            temporary.rename(path)
                        return number
                    except Exception:
                        if attempt == 9:
                            raise
                        time.sleep(min(30, 2 + 2 * attempt))
            count = (size + CHUNK - 1) // CHUNK
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for number in pool.map(fetch, range(count)):
                    if number % 16 == 0:
                        print(json.dumps({'asset': dest.name, 'completed_chunk': number, 'total_chunks': count}), flush=True)
            assembled = dest.with_name(dest.name + '.assembled')
            with assembled.open('wb') as out:
                for number in range(count):
                    with (parts / f'{number:06d}').open('rb') as src:
                        for data in iter(lambda: src.read(CHUNK), b''):
                            out.write(data)
            actual = digest(assembled)
            if assembled.stat().st_size != size or (item.get('sha256') and actual != item['sha256']):
                raise ValueError('Assembled size or SHA256 mismatch')
            assembled.rename(dest)
        actual = digest(dest)
        if dest.stat().st_size != int(item['size']) or (item.get('sha256') and actual != item['sha256']):
            raise ValueError('Final asset size or SHA256 mismatch')
        status.update(state='complete', actual_size=dest.stat().st_size, actual_sha256=actual)
    except Exception as error:
        status.update(state='failed', error=repr(error))
    status['finished_utc'] = timestamp()
    status_path.write_text(json.dumps(status, indent=2))
    print(json.dumps(status), flush=True)
    return status['state'] == 'complete'

manifest = json.loads(Path(sys.argv[1]).read_text())
ok = True
for item in manifest['assets']:
    ok = download(item) and ok
sys.exit(0 if ok else 1)
