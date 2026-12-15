"""Read aligned platform minute samples for the project's three admitted DLC jobs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import mean
import sys


HOME = Path(__file__).resolve().parents[1]
PRIOR = HOME.parent / '1207-simscale-ranked-pair/records/utilization/platform-20261207T003500Z/metrics'
JOBS = ('dlcxixhcbhkobgqd', 'dlc11yqzgrwk2fdt', 'dlcjguzuzzb9f98u')
sys.path.insert(0, str(HOME.parents[1] / 'dlc-gpu-report'))
from gpu_report.client import APIError, Client
from gpu_report.collect import fetch_metric, save


def utc_minute(text):
    value = datetime.fromisoformat(text).astimezone(timezone.utc)
    if value.second or value.microsecond:
        raise argparse.ArgumentTypeError('Use a minute boundary')
    return value


def measure(start, end):
    begin, finish = int(start.timestamp()), int(end.timestamp())
    if not begin < finish:
        raise ValueError('The start must precede the end')
    out = HOME / 'records/utilization' / f'{start:%Y%m%dT%H%MZ}-{end:%H%MZ}'
    (out / 'metrics').mkdir(parents=True, exist_ok=True)

    def fetch(job):
        with gzip.open(PRIOR / f'{job}.json.gz', 'rt') as source:
            stored, = json.loads(json.load(source)['query']['Dimensions'])
        if stored['jobId'] != job:
            raise ValueError(f'Prior platform identity does not match {job}')
        region = stored['regionId']
        identity = {'JobId': job, 'TenantId': stored['userId'], 'WorkspaceId': stored['workspaceId']}
        spec = {'job': identity, 'segments': [{'start': begin, 'end': finish}]}
        try:
            return fetch_metric(Client(region), spec, out, region), None
        except (APIError, OSError, ValueError, KeyError) as error:
            return {}, getattr(error, 'code', type(error).__name__)

    with ThreadPoolExecutor(max_workers=3) as workers:
        data = dict(zip(JOBS, workers.map(fetch, JOBS)))
    expected = set(range(begin + 60, finish + 1, 60))
    common = expected.intersection(*(points for points, _ in data.values()))
    rows = {}
    for job, (points, error) in data.items():
        rows[job] = {'observed_minutes': len(expected.intersection(points)),
                     'mean_percent': mean(points[t] for t in common) if common else None,
                     'query_error': error}
    output = {'window_start': start.isoformat(), 'window_end': end.isoformat(),
              'expected_minutes': len(expected), 'common_minutes': len(common), 'nodes': rows}
    save(out / 'summary.json', output)
    return out / 'summary.json', output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('start', type=utc_minute)
    parser.add_argument('end', type=utc_minute)
    args = parser.parse_args()
    path, result = measure(args.start, args.end)
    print(path, json.dumps(result, ensure_ascii=False))
