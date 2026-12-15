"""Compare exact native NAVTEST actions by the common original recording."""

import numpy as np

from anchor_explore import BENCH, OLD, ROOT, TASK, digest, read, unchanged
from recording_selection import per_scene


CURRENT = ROOT / 'NAVTEST'
PREVIOUS = OLD / 'NAVTEST'
CONTROL = TASK / 'runtime/edge-local-consensus/control-audit/official/TEST'


def main():
    v2 = CURRENT / 'v2'
    row_axis = per_scene(v2, read(v2 / 'complete.json'), 'bc-mean-joint-a33')
    recording, index, counts = np.unique(row_axis.log_name.str.rsplit('_', n=2).str[0], return_inverse=True, return_counts=True)
    if len(recording) != 44:
        raise ValueError('Matched source recording population changed')
    draws = np.random.default_rng(271419).multinomial(len(recording), np.full(len(recording), 1 / len(recording)), size=10000)
    data = {}
    for protocol in ('v1', 'v2'):
        ledger_path = CURRENT / f'{protocol}-ledger.json'
        ledger = read(ledger_path)
        native = CURRENT / protocol
        five = {'bc-single-pure': (BENCH / f'edge-full-sft-g2-test-{protocol}', 'bc-270991'),
                'drivor-single-pure': (BENCH / f'edge-full-sft-g2-test-{protocol}', 'drivor-v1-270991'),
                'original-mean-joint-a50': (PREVIOUS / protocol, 'joint-a50'),
                'original-mean-joint-a33': (CONTROL / f'native-{protocol}', 'same-epsilon-ungated'),
                'original-mean-single-column': (PREVIOUS / protocol, 'v1-e25-a33' if protocol == 'v1' else 'v2-e80-a50')}
        commands = {k: (native, k) for k in ledger['strategies']}
        commands.update(five)
        received, arrays = {}, {}
        for name, (folder, arm) in commands.items():
            receipt = folder / 'complete.json'
            frame = per_scene(folder, read(receipt), arm)
            if (not frame.index.equals(row_axis.index)
                    or (protocol == 'v2' and not frame.two_frame_extended_comfort.notna().equals(row_axis.two_frame_extended_comfort.notna()))):
                raise ValueError('Wrong complete NAVTEST request rows or extended-comfort mask')
            arrays[name] = 100 * frame.score.to_numpy()
            received[name] = digest(receipt)
        compare = []
        for suffix in ('joint-a33', 'joint-a50'):
            compare.extend([('bc-mean-' + suffix, 'bc-single-' + suffix),
                            ('bc-single-' + suffix, 'drivor-single-' + suffix),
                            ('bc-mean-' + suffix, 'original-mean-' + suffix),
                            ('drivor-single-' + suffix, 'original-mean-' + suffix)])
        one = protocol + ('-e25-a33' if protocol == 'v1' else '-e80-a50')
        compare.extend([('drivor-single-' + one, 'original-mean-single-column'),
                        ('bc-mean-pure', 'bc-single-pure'), ('bc-mean-joint-a33', 'bc-mean-pure'),
                        ('drivor-single-' + one, 'drivor-single-pure')])
        contrasts = {}
        for a, b in compare:
            diff = arrays[a] - arrays[b]
            sums = np.bincount(index, weights=diff)
            pair = (draws @ sums) / (draws @ counts)
            contrasts[a + ' minus ' + b] = {'difference': float(diff.mean()), 'ci95': np.quantile(pair, [.025, .975]).tolist()}
        data[protocol] = {'ledger': digest(ledger_path), 'receipt': received, 'native_mean': {k: float(v.mean()) for k, v in arrays.items()},
                          'contrasts': contrasts}
    unchanged(CURRENT / 'paired-anchors.json', {'scope': 'Pointwise native task comparisons after target exploration',
                                             'scenes': len(row_axis), 'recordings': len(recording), 'paired': data})
    print({k: v['contrasts']['bc-mean-joint-a33 minus original-mean-joint-a33'] for k, v in data.items()}, flush=True)


if __name__ == '__main__':
    main()
