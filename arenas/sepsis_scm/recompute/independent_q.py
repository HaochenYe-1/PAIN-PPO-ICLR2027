"""Admitted sepsis corrections against the exact conditional gain: recompute the paper numbers.

Reads results/independent_q/exact_<seed>.json (exact DP stage of experiments/independent_q/run.py) and
results/independent_q/nmax/nmax_<seed>.json (experiments/independent_q/evidence_cap.py). Numpy only.
Shares are pooled over items with a 95% seed-cluster percentile bootstrap (20,000 resamples).
    python3 recompute/independent_q.py
"""
import json
import os

import numpy as np

SEEDS = list(range(51000, 51024))
B = 20000
RNG_SEED = 20261107          # bootstrap seed of the reported intervals
LEVELS = ('1500', '300', '100', '40')


def ranks(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    return pearson(ranks(x), ranks(y)) if len(x) >= 3 else float('nan')


def boot_share(groups, rng_seed=RNG_SEED):
    """groups: per seed (n_pos, n). Pooled share with seed-cluster percentile bootstrap."""
    g = np.array([gg for gg in groups if gg[1] > 0], float)
    if len(g) == 0:
        return [float('nan')] * 3
    pt = g[:, 0].sum() / g[:, 1].sum()
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(g), size=(B, len(g)))
    s = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return [float(pt), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def compute(results_root):
    d = os.path.join(results_root, 'independent_q')
    X = {s: json.load(open(os.path.join(d, f'exact_{s}.json'))) for s in SEEDS}
    NM = {s: json.load(open(os.path.join(d, 'nmax', f'nmax_{s}.json'))) for s in SEEDS}
    R = {}
    # admitted corrections (stored memory, n_max = 1,500)
    per_seed = {s: X[s]['lessons'] for s in SEEDS}
    L_ = [r for s in SEEDS for r in per_seed[s]]
    R['n_lessons'] = len(L_)
    R['n_D_pos'] = int(sum(r['D'] > 0 for r in L_))
    R['share_D_pos'] = boot_share([(sum(1 for r in per_seed[s] if r['D'] > 0), len(per_seed[s])) for s in SEEDS])
    R['spearman_eff_D'] = spearman([r['eff'] for r in L_], [r['D'] for r in L_])
    sp_seed = [spearman([r['eff'] for r in per_seed[s]], [r['D'] for r in per_seed[s]]) for s in SEEDS
               if len(per_seed[s]) >= 5]
    R['spearman_per_seed_n'] = len(sp_seed)
    R['spearman_per_seed_n_pos'] = int(sum(x > 0 for x in sp_seed))
    R['n_reached_cap'] = int(sum(1 for r in L_ if r['n_j'] >= 1500))
    # every tested (key, axis, direction) with n >= 40: wrong passes
    tested = [c['dir'][v] for s in SEEDS for c in X[s]['candidates'] for v in ('0', '1')
              if c['dir'][v]['n'] >= 40 and np.isfinite(c['dir'][v]['mean'])]
    null = [t for t in tested if t['D'] <= 0]
    R['n_tested_D_le_0'] = len(null)
    R['n_pass_D_le_0'] = int(sum(t['pass'] for t in null))
    R['pass_given_D_le_0'] = float(np.mean([t['pass'] for t in null]))
    # single-realization corrections (one row per contrast, weighted by its number of events)
    ev = {s: X[s]['event_contrasts'] for s in SEEDS}
    R['n_events'] = int(sum(e['n_events'] for s in SEEDS for e in ev[s]))
    R['share_events_D_pos'] = boot_share([(sum(e['n_events'] for e in ev[s] if e['D_key'] > 0),
                                           sum(e['n_events'] for e in ev[s])) for s in SEEDS])
    # candidates tested across tapes and not admitted (status P1: n >= 40, no direction passes), tail direction

    def dt(c):
        return c['dir'][str(c['tail_dir'])]['D']
    g = [[c for c in X[s]['candidates'] if c['status'] == 'P1'] for s in SEEDS]
    R['n_P1'] = sum(map(len, g))
    R['share_P1_tail_D_pos'] = boot_share([(sum(dt(c) > 0 for c in gg), len(gg)) for gg in g])
    # evidence-cap sweep
    nm = {}
    for n in LEVELS:
        les = {s: NM[s]['levels'][n]['lessons'] for s in SEEDS}
        dirs = [x for s in SEEDS for x in NM[s]['levels'][n]['directions']
                if x['n'] >= 40 and x['mean'] is not None and np.isfinite(x['mean'])]
        flat = [x for s in SEEDS for x in les[s]]
        nm[n] = {'n_admitted': len(flat),
                 'share_D_pos': boot_share([(sum(x['D'] > 0 for x in les[s]), len(les[s])) for s in SEEDS]),
                 'n_D_lt_-0.005': int(sum(x['D'] < -0.005 for x in flat)),
                 'mean_eff_minus_D': float(np.mean([x['eff'] - x['D'] for x in flat])),
                 'P_pass_given_D_le_0': float(np.mean([x['pass'] for x in dirs if x['D'] <= 0])),
                 'P_pass_given_D_gt_0.01': float(np.mean([x['pass'] for x in dirs if x['D'] > 0.01])),
                 'n_tested_dirs': len(dirs), 'n_pass': int(sum(x['pass'] for x in dirs))}
    R['nmax'] = nm
    R['_checks'] = [
        ('n_max = 1,500 reproduces the stored memory and the recorded verification means (seeds)',
         all(NM[s]['pool_visits_equal_recorded'] and NM[s]['levels']['1500']['mem_check_vs_fork']['keys_equal'] and
             not NM[s]['levels']['1500']['mem_check_vs_fork']['field_mismatch'] and
             NM[s]['levels']['1500']['dir_means_equal_exact_json'] for s in SEEDS), ''),
        ('every reused D equals the DP recomputation (all levels, all seeds)',
         all(NM[s]['levels'][n]['reused_D_equal_DP'] for s in SEEDS for n in LEVELS), ''),
        ('same tested-direction set at every n_max', len({nm[n]['n_tested_dirs'] for n in LEVELS}) == 1,
         str({n: nm[n]['n_tested_dirs'] for n in LEVELS})),
        ('n_max = 1,500 row equals the main analysis (admitted, share D > 0, passing directions)',
         nm['1500']['n_admitted'] == R['n_lessons'] and nm['1500']['share_D_pos'][0] == R['share_D_pos'][0] and
         nm['1500']['n_pass'] == sum(t['pass'] for t in tested), ''),
        ('admission reconstructed from the recorded verifier calls equals the stored memory (seeds)',
         all(X[s]['reconstruct_equal_stored'] for s in SEEDS), ''),
        ('lambda = 1: exact D = 0 for every stored target and its opposite',
         max(X[s]['ka_b_lambda1_max_absD'] for s in SEEDS) < 1e-12, ''),
    ]
    return R


def _ci(t):
    return f'{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]'


def _row(id_, where, quantity, paper, value):
    return dict(id=id_, where=where, quantity=quantity, paper=paper, value=value, match=(paper == value))


PAPER_TABLE = {   # tab:sepsis-nmax, as printed: admitted, D > 0, D < -0.005, wrong passes, true passes, gain - D
    '1500': ('287', '0.906 [0.861,0.942]', '12', '0.005', '0.53', '+0.013'),
    '300': ('202', '0.842 [0.758,0.907]', '23', '0.006', '0.38', '+0.033'),
    '100': ('152', '0.697 [0.603,0.778]', '43', '0.008', '0.23', '+0.081'),
    '40': ('134', '0.507 [0.427,0.600]', '58', '0.012', '0.15', '+0.165'),
}


def numbers(results_root=None):
    if results_root is None:
        results_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    R = compute(results_root)
    nm = R['nmax']
    w = 'app:sepsis-independent-q'
    rows = [
        _row('iq_admitted', w, 'corrections stored at the retention fork (24 seeds)', '287', f"{R['n_lessons']}"),
        _row('iq_D_pos_n', w, 'stored corrections with exact gain D > 0', '260', f"{R['n_D_pos']}"),
        _row('iq_D_pos_share', w, 'share of stored corrections with D > 0 [95% CI]', '0.906 [0.861,0.942]',
             _ci(R['share_D_pos'])),
        _row('iq_wrong_pass', w, 'P(pass | D <= 0) per tested direction', '0.005', f"{R['pass_given_D_le_0']:.3f}"),
        _row('iq_wrong_pass_counts', w, 'passing directions with D <= 0, of tested directions with D <= 0',
             '30 of 5,783', f"{R['n_pass_D_le_0']} of {R['n_tested_D_le_0']:,}"),
        _row('iq_spearman', w, 'Spearman(stored paired gain, D), pooled', '0.68', f"{R['spearman_eff_D']:.2f}"),
        _row('iq_spearman_seeds', w, 'seeds with positive within-seed Spearman, of seeds with >= 5 corrections',
             '20 of the 21', f"{R['spearman_per_seed_n_pos']} of the {R['spearman_per_seed_n']}"),
        _row('iq_events_n', w, 'single-tape corrections that saved the patient on one recorded death', '248,004',
             f"{R['n_events']:,}"),
        _row('iq_events_share', w, 'share of single-tape corrections with D > 0 [95% CI]', '0.114 [0.097,0.132]',
             _ci(R['share_events_D_pos'])),
        _row('iq_rejected_n', w, 'candidates tested across tapes and not admitted', '5,206', f"{R['n_P1']:,}"),
        _row('iq_rejected_share', w, 'share of those with D > 0 in the direction the deaths pointed to [95% CI]',
             '0.070 [0.058,0.082]', _ci(R['share_P1_tail_D_pos'])),
        _row('iq_cap_from', w, 'share D > 0 at cap 1,500', '0.906', f"{nm['1500']['share_D_pos'][0]:.3f}"),
        _row('iq_cap_to', w, 'share D > 0 at cap 40', '0.507', f"{nm['40']['share_D_pos'][0]:.3f}"),
        _row('iq_cap_wrong_range', w, 'P(pass | D <= 0): smallest and largest over the four caps', '0.005 and 0.012',
             f"{min(nm[n]['P_pass_given_D_le_0'] for n in LEVELS):.3f} and "
             f"{max(nm[n]['P_pass_given_D_le_0'] for n in LEVELS):.3f}"),
        _row('iq_cap_power', w, 'P(pass | D > 0.01) at caps 1,500 and 40', '0.53 to 0.15',
             f"{nm['1500']['P_pass_given_D_gt_0.01']:.2f} to {nm['40']['P_pass_given_D_gt_0.01']:.2f}"),
        _row('iq_reached_cap', w, 'stored corrections verified on the full 1,500 episodes', '173 of the 287',
             f"{R['n_reached_cap']} of the {R['n_lessons']}"),
        _row('iq_table_seeds', 'tab:sepsis-nmax caption', 'seeds', '24', f'{len(SEEDS)}'),
    ]
    names = ('admitted', 'D>0 [95% CI]', 'D<-0.005 (count)', 'wrong passes P(pass|D<=0)', 'true passes P(pass|D>0.01)',
             'stored gain minus D (mean)')
    for n in LEVELS:
        x = nm[n]
        vals = (f"{x['n_admitted']}", _ci(x['share_D_pos']), f"{x['n_D_lt_-0.005']}", f"{x['P_pass_given_D_le_0']:.3f}",
                f"{x['P_pass_given_D_gt_0.01']:.2f}", f"{x['mean_eff_minus_D']:+.3f}")
        for i, (nmname, p, v) in enumerate(zip(names, PAPER_TABLE[n], vals)):
            rows.append(_row(f'nmax_{n}_{i}', f'tab:sepsis-nmax, cap {n}', nmname, p, v))
    return rows


def checks(results_root=None):
    if results_root is None:
        results_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    return compute(results_root)['_checks']


def _print(rows, chks):
    print(f"{'id':<22} {'paper':>22} {'value':>22}  match  quantity")
    for r in rows:
        print(f"{r['id']:<22} {r['paper']:>22} {r['value']:>22}  {'yes' if r['match'] else 'NO ':<5}  {r['quantity']}")
    print(f"{sum(r['match'] for r in rows)}/{len(rows)} match")
    for name, ok, det in chks:
        print(('  OK    ' if ok else '  FAIL  ') + name + ('  ' + det if det else ''))


if __name__ == '__main__':
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    _print(numbers(root), checks(root))
