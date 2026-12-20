"""Derived descriptive contrasts, from tracked summaries only. Run with Python 3.9+."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'noisemap20-stage2'


def read(path):
    return json.loads((SRC / (path + '.json')).read_bytes())


def count(pct, n):
    k = pct * n / 100
    if abs(k - round(k)) > 1e-5:
        raise ValueError(f'not a pooled count: {k}')
    return round(k)


def paired(x, n):
    # Cell deltas are contributions on the full panel, not conditional averages.
    ds = x['delta_S'][0]
    passed = sum(x['pass_' + g + '_delta_S'][0] for g in ('01', '11'))
    won = sum(x['pass_hit_' + g + '_delta_S'][0] for g in ('01', '11'))
    cells = {}
    for g in ('00', '01', '10', '11'):
        mass = x['pass_hit_' + g + '_mass'][0]
        k = count(mass, n) if n else None
        d = x['pass_hit_' + g + '_delta_S'][0]
        cells[g] = dict(n=k, pct=mass, contribution=d, mean_change=d*100/mass if mass else None)
    assert abs(sum(a['pct'] for a in cells.values())-100) < 1e-6
    assert abs(sum(a['contribution'] for a in cells.values()) - ds) < 1e-7
    return dict(S=x['delta_S'], FH=x['delta_pass_hit'], FHS=x['delta_hit_R'],
                new_W=won, new_F_miss=passed-won, new_fail=ds-passed,
                new_W_over_net=won/ds if ds else None, W_transition=cells)


def bounds(new, old):
    def level(name, item):
        a = read(f'attribution/controls/992/60/{name}')
        return count(a['groups']['all']['single'][item][0], 992*2*8)
    data = read(f'attribution/mechanism/992/60/{new}-minus-{old}')['all']['mean']
    def c(name):
        return count(data[name][0], 992*2*8)
    start, end = [level(g, 'matched90') for g in (old, new)]
    inside, enter, leave = [c('matched90_'+k) for k in ('common', 'gain', 'loss')]
    assert start + inside + enter + leave == end
    assert level(old, 'FH') + c('gain') - c('loss') == level(new, 'FH')
    lost = -leave + max(0, -inside)
    return dict(old_W90=start, new_W90=end, net_in_common_W=inside,
                high_enter_W=enter, high_leave_W=-leave, min_W90_losses=lost,
                min_W90_gains=end-start+lost, max_retention=(start-lost)/start,
                W_lost=c('loss'), W_gained=c('gain'),
                W_loss_F_only=c('loss_only_pass_fail'), W_loss_H_only=c('loss_only_hit_fail'),
                W_loss_both=c('loss_both_fail'))


def derive():
    summary = {}
    for panel, n in [(256, None), (992, 1984)]:  # Only 992 has equal log sizes.
        d = read(f'attribution/report/{panel}/vs-D0')
        names = ['FullFP', 'FullR', 'H1', 'H2', 'H3', 'H4']
        parts = {name: paired(d[name]['cross'], n) for name in names}
        ref = read(f'attribution/report/{panel}/vs-FullFP')
        parts['H3-FullFP'] = paired(ref['H3']['cross'], n)
        summary[str(panel)] = parts
    g = {a+'-'+b: bounds(a, b) for a, b in [('G1','G0'), ('G2','G1'), ('G2','G0')]}
    ct = read('attribution/g19/table')['classes']['overall']['counts']
    repair = ct['G1_F'] - ct['origin_F']  # replacements always pass F by construction
    refresh = ct['changed_G1'] - repair
    obs = {}
    for p in ('256', '620', '304'):
        if p == '304':
            a = read('crosslog/aggregate')['P2_contrasts']['D0_full_balanced-start']
        else:
            a = read('p2-readout/panel-'+p)['D0']['full']['balanced']['vs_start']
        obs[p] = dict(R=a['R'], M=a['M'], MP=a['MP'],
                      implied_MS_point=(7*a['M'][0]+5*a['MP'][0])/12)
    return dict(units='score points and percentage points, ratios as fractions. Source CIs only.',
                routing_vs_D0_e50=summary, fixed_requests_e60_992=g,
                G1_changed=dict(repaired=repair, refreshed=refresh,
                                refreshed_share=refresh/ct['changed_G1']),
                balanced_full_readout_vs_start_e100=obs)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    out = HERE / 'evidence.json'
    result = derive()
    if p.parse_args().check:
        if json.loads(out.read_bytes()) != result:
            raise SystemExit('Archived inputs or derived results differ')
        print('OK: paired sums, count identities, retention bounds and readouts')
    else:
        out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
