"""Summarize 1 Hz accelerator readings within verified warm training windows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def summarize(samples, windows, cards):
    duration = sum(end - begin for begin, end in windows)
    scores = {card: [0., 0., 0., 0.] for card in cards}
    for row, next_row in zip(samples, samples[1:]):
        t = row['t']
        next_t = min(next_row['t'], t + 3)
        seconds = sum(max(0, min(end, next_t) - max(begin, t)) for begin, end in windows)
        if not seconds:
            continue
        for device, (util, mem_mib) in row['cards'].items():
            card = int(device)
            if card in scores:
                stats = scores[card]
                stats[0] += seconds
                stats[1] += seconds * util
                stats[2] += seconds * mem_mib / 1024
                stats[3] = max(stats[3], mem_mib / 1024)
    return {str(card): dict(coverage=seconds / duration, util_pct=util / seconds,
                            memory_gib=mem / seconds, peak_gib=peak)
            for card, (seconds, util, mem, peak) in scores.items() if seconds}


def sync_windows(row, warmup):
    windows = defaultdict(list)
    for step in row['rounds']:
        if step['case_offset'] < warmup:
            continue
        start = step['round_started_epoch']
        collected = start + step['collection_seconds']
        scored = collected + step['score_tail_seconds']
        end = start + step['round_seconds']
        windows['full'].append((start, end))
        windows['sampling'].append((start, collected))
        windows['scoring_tail'].append((collected, scored))
        windows['update_and_publish'].append((scored, end))
    return windows


def async_hot_window(package, run, rank, row):
    receipt = package / 'work' / run / f'node-{rank}' / 'finished.json'
    if receipt.is_file():
        finished = load(receipt)
        return finished['start'], finished['start'] + finished['duration']
    if row.get('hot_window'):
        window = row['hot_window']
        return window['start'], window['start'] + window['duration']
    if rank != 0:
        raise FileNotFoundError(receipt)
    hot = [group for group in row['groups'] if group['group'] >= row['warmup_groups']]
    first = min(episode['simulation_start_epoch_s'] for group in hot for episode in group['pair'])
    duration = 3600 * len(hot) / row['hot_performance']['combinations_per_hour']
    return first, first + duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--nodes', type=int, default=3)
    a = parser.parse_args()
    package = Path(__file__).resolve().parent
    evidence = package / 'evidence'
    warmup = load(evidence / f'{a.run}.json')['warmup_groups']
    ranks = []
    for rank in range(a.nodes):
        folder = evidence / f'{a.run}-r{rank}'
        row = load(folder / 'result.json')
        samples = [json.loads(line) for line in (folder / 'accelerators.jsonl').read_text().splitlines()]
        if 'rounds' in row:
            windows = sync_windows(row, warmup)
            devices = sorted({int(card) for sample in samples for card in sample['cards']})
            ranks.append({phase: summarize(samples, window, devices) for phase, window in windows.items()})
        else:
            window = [async_hot_window(package, a.run, rank, row)]
            ranks.append({role: summarize(samples, window, row[role]) for role in ('drivers', 'renderers', 'trainers')})
    print(json.dumps({'run': a.run, 'nodes': ranks}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
