"""Publication layout for the already accepted nine construction controls; no new data."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    os.environ['MPLCONFIGDIR'] = str(ROOT / 'runtime/frontend_clear_v2')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    baseline = read(ROOT / 'resources/NEW_BASELINE.json')
    graph = read(ROOT / 'resources/LIBRARY_TASK_GRAPH.json')
    groups = []
    sources = []
    intervals = [0.]
    for kind, title in [('A1_SHUFFLE', 'Cross-session shuffled pairs'),
                        ('A3_RANDOM_GROUP', 'Size-matched random groups'),
                        ('A4_RANDOM384', 'Independent 384D biases')]:
        values = []
        for model in sorted([x for x in graph['models'] if x['kind'] == kind],
                            key=lambda x: x['construction_seed']):
            cfg = read(model['config']['path'])
            path = ROOT / 'accepted' / (cfg['name'] + '.json')
            result = read(path)
            score = result['population_metrics']['TEST']['ePDMS']
            delta = result['main_TEST_delta']
            lo, hi = result['TEST_session_paired_95pct']
            assert abs(score - baseline['TEST'] - delta) < 1e-9
            values.append(dict(score=score, delta=delta, low=lo, high=hi))
            intervals += [delta, lo, hi]
            sources.append(ref(path))
        assert len(values) == 3
        groups.append((title, values))
    output = ROOT / 'figures_frontend_clear_v2'
    output.mkdir(exist_ok=False)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.8), sharey=True, layout='constrained')
    for ax, (title, values) in zip(axes, groups):
        for j, value in enumerate(values):
            ax.vlines(j, value['low'], value['high'], color='#397c93', lw=1.5)
            ax.hlines([value['low'], value['high']], j - .055, j + .055, color='#397c93', lw=1.5)
            ax.plot(j, value['delta'], 'o', color='#397c93', ms=5)
            ax.annotate(f"{value['score']:.3f}", (j, value['high']), xytext=(0, 5),
                        textcoords='offset points', ha='center', va='bottom', fontsize=8,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.97, pad=.25))
        ax.axhline(0, color='#66836f', ls='--', lw=1.2)
        ax.set_ylim(min(intervals) - .17, max(intervals) + .18)
        ax.set_xlim(-.38, 2.38)
        ax.set_xticks([0, 1, 2], ['Bank 1', 'Bank 2', 'Bank 3'])
        ax.set_title(title)
        ax.grid(axis='y', alpha=.14)
    axes[0].set_ylabel('TEST ordinary minus frozen main / ePDMS')
    fig.suptitle('Construction controls: absolute TEST labels, paired delta intervals\n'
                 'Three construction seeds; one matching training seed; shared vertical scale', fontsize=10)
    files = []
    for extension in ['png', 'svg', 'pdf']:
        path = output / ('frontend_all_banks_v1.' + extension)
        fig.savefig(path, dpi=230, bbox_inches='tight')
        files.append(ref(path))
    plt.close(fig)
    with (output / 'COMPLETE.json').open('x') as handle:
        json.dump(dict(status='COMPLETE_B16_CLEAR_FRONTEND_FIGURE', files=files,
                       source_results=sources, baseline=ref(ROOT / 'resources/NEW_BASELINE.json'),
                       same_numeric_data=True, shared_vertical_limits=True,
                       labels_above_interval_caps=True, x_padding_keeps_labels_inside=True,
                       no_new_GPU_experiment=True), handle, indent=2)
        handle.write('\n')
    print('CLEAR_FRONTEND_FIGURE_PREPARED', flush=True)


if __name__ == '__main__':
    main()
