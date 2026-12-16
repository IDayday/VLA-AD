"""Build anonymous tables from the original experiment tree. Does not run any models."""
import csv, gzip, io, json, sys
from pathlib import Path
from contextlib import contextmanager

OUT = Path(__file__).resolve().parents[1] / 'results'


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


@contextmanager
def table(name, columns):
    with (OUT / (name + '.csv.gz')).open('wb') as f:
        with gzip.GzipFile(fileobj=f, mode='wb', mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf8', newline='') as text:
                writer = csv.writer(text, lineterminator='\n')
                writer.writerow(['arm', 'case', 'group', *columns])
                yield writer.writerow


def codes(groups):
    return {v: i for i, v in enumerate(sorted(set(groups)))}


def navtest(root):
    sources = {28: 'rl world world_inertia learned_smooth', 35: 'sg_value edge_value sg_intent prior_intent',
               36: 'slope rate rate_pair', 37: 'imitation feasible quality factorized', 38: 'sg_frame world_last sg_last'}
    columns = ['score', 'no_at_fault_collisions', 'drivable_area_compliance', 'ego_progress',
               'time_to_collision_within_bound', 'two_frame_extended_comfort']
    identity = None
    with table('navtest', columns) as emit:
        for version, methods in sources.items():
            folder = root / f'research_v{version}'
            if version != 28:
                paired = read(folder / 'paired.json')
                assert paired['n'] == 12146 and paired['logs'] == 136
                (OUT / f'v{version}_paired.json').write_text(json.dumps(paired, indent=2) + '\n')
            for name in methods.split():
                data = rows(folder / 'score' / (name + '.csv'))
                sequence = [(r['token'], r['log_name']) for r in data]
                if identity is None:
                    identity = sequence
                    groups = codes(r[1] for r in identity)
                assert identity == sequence and len(set(t for t, _ in sequence)) == len(sequence) == 12146
                for i, r in enumerate(data):
                    assert r['valid'] == 'True'
                    emit([name, i, groups[r['log_name']], *(r[k] for k in columns)])


def hugsim(root):
    cols = 'hdscore rc pdms nc dac ttc c collision clean_finish steps model_s'.split()
    seen = {}
    with table('hugsim', cols) as emit:
        for method in ['edge', 'refiner', 'compat', 'blind']:
            data = rows(root / 'hugsim' / ('sync' + method) / 'paired.csv')
            assert len(data) == 872
            for name in sorted(set(r['arm'] for r in data)):
                items = sorted((r for r in data if r['arm'] == name), key=lambda x: x['case'])
                sequence = [(x['case'], x['scene']) for x in items]
                if not seen:
                    reference = sequence
                    groups = codes(x[1] for x in sequence)
                assert sequence == reference and len(set(x[0] for x in sequence)) == len(items) == 436
                metrics = [[r[k] for k in cols[:-1]] for r in items]
                if name in seen:
                    assert name == 'sgdrive' and seen[name] == metrics
                    continue
                seen[name] = metrics
                for i, r in enumerate(items):
                    emit([name, i, groups[r['scene']], *(r[k] for k in cols)])


def navsafe(root):
    src = read(root / 'research_v26/navsafe_sources.json')
    groups = codes(src.values())
    cols = 'driving_score success termination collisions frames_scored'.split()
    with table('navsafe', cols) as emit:
        for name in ['rl', 'refiner']:
            q = read(root / 'navsafe/aggregate' / (name + '_8') / 'report.json')
            data = sorted(q['cells'], key=lambda r: r['token'])
            assert len(data) == q['aggregate']['scored'] == len(src) == 280
            assert [x['token'] for x in data] == sorted(src)
            for i, r in enumerate(data):
                assert r['status'] == 'scored'
                emit([name, i, groups[src[r['token']]], *(r[k] for k in cols)])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 2
    root = Path(sys.argv[1])
    navtest(root)
    hugsim(root)
    navsafe(root)
