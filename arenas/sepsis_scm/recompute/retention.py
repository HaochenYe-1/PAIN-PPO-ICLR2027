"""Recompute the sepsis numbers of the distribution-shift experiment, the memory controls (severity-only memory,
two other backbones) and the retention fork (stage A, stage B groups, EWC / A-GEM, EWC strength) from the raw
result files. numpy, scipy and the standard library only.

    python3 recompute/retention.py            prints the table (paper string, recomputed value, match)

Statistics:
  ci()    seed-cluster bootstrap of the mean, 20,000 resamples, np.random.RandomState(0), 95% percentile interval
          (distribution shift, severity-only memory, backbones).
  ci_e1() paired bootstrap over the 24 fork seeds, np.random.default_rng(20261106), 20,000 resamples (one index
          matrix), 95% percentile interval (retention fork).
Inputs (relative to results_root):
  drift/d_<seed>.json                                   seeds 38000-38011 and 39000-39011
  memory_controls/<tag>_<seed>.json                     tags S1_lam0.25, S1_lam0.57, S1_lam0.81, S2, relu256, onehot
  main_results/**.json                                  PAIN-PPO arm (pain_final) of tags S1_lam* and S2 (same seeds,
                                                        same machine), for PAIN minus the severity-only memory
  retention_fork/stage_b/B_<seed>_f<f>_<grp>_r<rho>.json    groups none, pain1, replay, replay2; seeds 51000-51023
  retention_fork/continual/B_<seed>_f<f>_<grp>_r<hp>.json   EWC (lambda 400 and 0.4) and A-GEM (memory 2,048)
  retention_fork/ewc_lambda_dev/B_<seed>_f<f>_ewc_r<lam>.json   EWC grid on the development seeds 50000-50005
  retention_fork/controls/                              EWC lambda = 0 and A-GEM without projection next to the
                                                        no-memory run from the same fork point
"""
import glob
import json
import os
import statistics as st
from collections import defaultdict

import numpy as np

J = lambda p: json.load(open(p))
FS, FSEEDS = (1.0, 0.1, 0.02, 0.0), list(range(51000, 51024))
B38, B39 = list(range(38000, 38012)), list(range(39000, 39012))
S1T, S2T = ('S1_lam0.25', 'S1_lam0.57', 'S1_lam0.81'), 'S2'
TEX = 'tex line'


def ci(x, B=20000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def ci_e1(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(20261106)
    b = rng.integers(0, len(x), (20000, len(x)))
    m = x[b].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summ(x):
    x = np.asarray(x, float)
    lo, hi = ci(x)
    return dict(n=len(x), mean=float(x.mean()), ci=[lo, hi], pos=int((x > 0).sum()), neg=int((x < 0).sum()))


def s4(d):
    return f"{d['mean']:+.4f} [{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}]"


def neg3(m, lo, hi):
    """A negative effect printed as a positive amount: 'lowers by 0.017 [0.007,0.027]'."""
    return f'{-m:.3f} [{-hi:.3f},{-lo:.3f}]'


def rng3(vals, sign=False):
    lo, hi = min(vals), max(vals)
    return (f'{lo:+.3f} to {hi:+.3f}' if sign else f'{lo:.3f} to {hi:.3f}')


class Rows(list):
    def add(self, id_, where, quantity, paper, value, match=None):
        self.append(dict(id=id_, where=where, quantity=quantity, paper=paper, value=value,
                         match=bool(paper == value) if match is None else bool(match)))


# ------------------------------------------------------------------ distribution shift
def _drift(root, R):
    DR = {}
    for p in glob.glob(os.path.join(root, 'drift', 'd_*.json')):
        r = J(p); DR[r['seed']] = r
    assert sorted(DR) == B38 + B39, sorted(DR)

    def d(seeds, a, b, side='A'):
        return summ([DR[s]['arms'][a][side] - DR[s]['arms'][b][side] for s in seeds])
    g24 = d(B38 + B39, 'pain_final', 'none')
    d16 = d(B39, 'pain_final', 'reh16_final')
    d512 = d(B39, 'pain_final', 'reh512_final')
    danc = d(B39, 'pain_final', 'anchor_final')
    anc = d(B39, 'anchor_final', 'none')
    W = 'tab:ablation-map'
    R.add('ablation.rehearse_same_size', W + ', ' + TEX + ' 1850', 'drift: PAIN minus rehearsal of 16 entries (A return, 39000 block)',
          'PAIN ahead by +0.0254 [+0.0005,+0.0474], 10/12', f"PAIN ahead by {s4(d16)}, {d16['pos']}/{d16['n']}")
    R.add('ablation.rehearse_all', W + ', ' + TEX + ' 1851', 'drift: PAIN minus rehearsal of up to 512 entries',
          'PAIN ahead by +0.0351 [+0.0095,+0.0583], 11/12', f"PAIN ahead by {s4(d512)}, {d512['pos']}/{d512['n']}")
    W = 'app:sepsis, ' + TEX + ' 2182'
    ph39 = float(np.median([DR[s]['phase1_pS_A'] for s in B39]))
    R.add('drift.pS_at_shift', W, 'median p_S of the stored entries at the shift (39000 block; 24-seed median %.3f)'
          % float(np.median([DR[s]['phase1_pS_A'] for s in B38 + B39])), '0.13', f'{ph39:.2f}')
    R.add('drift.pain_vs_none', W, 'drift: PAIN minus backbone, A return, 24 seeds',
          '+0.0445 [+0.0237,+0.0655] (20 of 24 seeds)', f"{s4(g24)} ({g24['pos']} of {g24['n']} seeds)")
    R.add('drift.rehearse_same_size', W, 'PAIN minus rehearsal of 16 entries',
          '+0.0254 [+0.0005,+0.0474] (10 of 12)', f"{s4(d16)} ({d16['pos']} of {d16['n']})")
    R.add('drift.rehearse_all', W, 'PAIN minus rehearsal of up to 512 entries',
          '+0.0351 [+0.0095,+0.0583] (11 of 12)', f"{s4(d512)} ({d512['pos']} of {d512['n']})")
    a = DR[39000]['arms']['reh16_final']
    R.add('drift.rehearsal_agreement', W, 'seed 39000, rehearsal (16): p of the stored actions at the shift / at the end',
          '0.920 / 0.960', f"{a['own_pS_before']:.3f} / {a['own_pS_ckpt']['1600']:.3f}")
    R.add('drift.anchor_lead', W, 'PAIN minus anchor with the targets swapped',
          '+0.0247 (11 of 12 seeds)', f"{danc['mean']:+.4f} ({danc['pos']} of {danc['n']} seeds)")
    med = lambda arm: float(np.median([DR[s]['arms'][arm]['pS_anchor_after'] for s in B39]))
    R.add('drift.anchor_agreement', W, 'median agreement with the swapped targets at the end: anchor / backbone',
          '0.896 / 0.682', f"{med('anchor_final'):.3f} / {med('none'):.3f}")
    R.add('drift.anchor_vs_none', W, 'anchor with the targets swapped minus backbone',
          '+0.015 [-0.012,+0.047]', f"{anc['mean']:+.3f} [{anc['ci'][0]:+.3f},{anc['ci'][1]:+.3f}]")


# ------------------------------------------------------------------ severity-only memory and backbones
def _main_results_pain(root):
    """pain_final returns of the main-result runs of tags S1_lam* and S2, read from results/main_results."""
    out = defaultdict(dict)
    for p in glob.glob(os.path.join(root, 'main_results', '**', '*.json'), recursive=True):
        try:
            r = J(p)
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(r, dict) or r.get('tag') not in S1T + (S2T,) or 'pain_final' not in r.get('arms', {}):
            continue
        v = r['arms']['pain_final']['eval']['mean_return']
        assert out[r['tag']].get(r['seed'], v) == v, ('two different main-result runs', r['tag'], r['seed'])
        out[r['tag']][r['seed']] = v
    return out


def _memory_controls(root, R):
    SEG = defaultdict(dict)
    for p in glob.glob(os.path.join(root, 'memory_controls', '*.json')):
        r = J(p); SEG[r['tag']][r['seed']] = r
    ret = lambda r, a: r['arms'][a]['eval']['mean_return']
    for t in S1T + (S2T,):
        assert sorted(SEG[t]) == list(range(11000 if t != S2T else 13000, (11000 if t != S2T else 13000) + 16)), t

    def pooled(get):
        x = [np.mean([get(t, s) for t in S1T]) for s in range(11000, 11016)]
        x += [get(S2T, s) for s in range(13000, 13016)]
        return summ(x)
    sev = pooled(lambda t, s: ret(SEG[t][s], 'severity_final') - ret(SEG[t][s], 'none'))
    dth = pooled(lambda t, s: 100 * (SEG[t][s]['arms']['severity_final']['eval']['death_rate'] - SEG[t][s]['arms']['none']['eval']['death_rate']))
    W = 'app:sepsis, ' + TEX + ' 2151'
    R.add('severity.vs_none', W, 'severity-only memory minus backbone, 32 seed clusters (printed as a reduction)',
          '0.017 [0.007,0.027]', neg3(sev['mean'], *sev['ci']))
    R.add('severity.mortality', W, 'severity-only memory minus backbone, mortality in percentage points (%+.4f)' % dth['mean'],
          '0.9', f"{dth['mean']:.1f}")
    MR = _main_results_pain(root)
    if all(len(MR[t]) == 16 for t in S1T + (S2T,)):
        lead = pooled(lambda t, s: MR[t][s] - ret(SEG[t][s], 'severity_final'))
        R.add('severity.pain_lead', W, 'PAIN-PPO (main results) minus severity-only memory, 32 clusters',
              '+0.0402 [+0.0292,+0.0517] (29 of 32 clusters)', f"{s4(lead)} ({lead['pos']} of {lead['n']} clusters)")
    else:
        R.add('severity.pain_lead', W, 'PAIN-PPO (main results) minus severity-only memory, 32 clusters',
              '+0.0402 [+0.0292,+0.0517] (29 of 32 clusters)',
              'main_results files missing: ' + str({t: len(MR[t]) for t in S1T + (S2T,)}), match=False)
    W = 'app:sepsis, ' + TEX + ' 2184'
    for t, lab, paper in (('relu256', '136,969-parameter ReLU backbone', '+0.0398 [+0.0190,+0.0612]'),
                          ('onehot', '144-dimensional one-hot backbone', '+0.0458 [+0.0233,+0.0676]')):
        dn = sorted(SEG[t])
        x = summ([ret(SEG[t][s], 'pain_final') - ret(SEG[t][s], 'none') for s in dn])
        R.add(f'backbone.{t}', W, f'PAIN minus backbone, {lab}, {len(dn)} seeds', paper, s4(x))
    R.add('backbone.n', W, 'seeds per backbone', '12 seeds each',
          f"{len(SEG['relu256'])} seeds each" if len(SEG['relu256']) == len(SEG['onehot']) else 'unequal')


# ------------------------------------------------------------------ retention fork
def _fork_load(root):
    FB = {}
    for p in glob.glob(os.path.join(root, 'retention_fork', 'stage_b', 'B_*.json')):
        r = J(p); FB[(r['grp'], r['seed'], r['f'])] = r
    for p in glob.glob(os.path.join(root, 'retention_fork', 'continual', 'B_*.json')):
        r = J(p)
        g = {'ewc': 'ewc400' if abs(float(r['rho']) - 400) < 1e-9 else 'ewc0.4', 'agem': 'agem'}.get(r['grp'], r['grp'])
        FB[(g, r['seed'], r['f'])] = r
    for g in ('none', 'pain1', 'ewc400', 'ewc0.4', 'agem', 'replay', 'replay2'):
        for f in FS:
            miss = [s for s in FSEEDS if (g, s, f) not in FB]
            assert not miss, (g, f, miss)
    return FB


def _fork(root, R):
    FB = _fork_load(root)
    end = lambda d, k: d['curve'][-1][k] - d['curve'][0][k]
    cell = lambda g, f, k='pS': float(st.median(FB[(g, s, f)]['curve'][-1][k] for s in FSEEDS))

    def pair(a, b, f, k, delta=True):
        if delta:
            dd = [end(FB[(a, s, f)], k) - end(FB[(b, s, f)], k) for s in FSEEDS]
        else:
            dd = [FB[(a, s, f)]['curve'][-1][k] - FB[(b, s, f)]['curve'][-1][k] for s in FSEEDS]
        return ci_e1(dd)
    pS0 = float(st.median(FB[('none', s, 1.0)]['curve'][0]['pS'] for s in FSEEDS))
    none_ps = [cell('none', f) for f in FS]
    pain_ps = [cell('pain1', f) for f in FS]
    none_viol = [cell('none', f, 'viol') for f in FS]
    pn_ps = [pair('pain1', 'none', f, 'pS') for f in FS]
    pn_B = [pair('pain1', 'none', f, 'B') for f in FS]
    rn_B1, rn_A1 = pair('replay', 'none', 1.0, 'B'), pair('replay', 'none', 1.0, 'A')
    p2_ps1, p2_B1 = pair('pain1', 'replay2', 1.0, 'pS'), pair('pain1', 'replay2', 1.0, 'B')

    W = 'sec:exp-stress, ' + TEX + ' 471'
    R.add('fork.main.pS_fork', W, 'median over seeds of the mean p_S of the stored states at the fork', '0.98', f'{pS0:.2f}')
    R.add('fork.main.none', W, 'no memory, median p_S at the end, range over the four shares', '0.75-0.80',
          f'{min(none_ps):.2f}-{max(none_ps):.2f}')
    R.add('fork.main.replay', W, 'replay to saturation, median p_S at the end (all shares)', '1.00',
          f"{min(cell('replay', f) for f in FS):.2f}")
    R.add('fork.main.replay_cost', W, 'replay minus no memory, family-B return at f = 1 (printed as a cost)', '0.017',
          f'{-rn_B1[0]:.3f}')
    R.add('fork.main.pain', W, 'PAIN-PPO, median p_S at the end (all shares)', '0.999', rng3(pain_ps).split(' to ')[0]
          if round(min(pain_ps), 3) == round(max(pain_ps), 3) else rng3(pain_ps))
    mx = max(abs(x[0]) for x in pn_B)
    R.add('fork.main.pain_B', W, 'PAIN-PPO minus no memory, family-B return, largest |mean| over the shares (%.4f)' % mx,
          'within 0.014', 'within 0.014' if mx <= 0.014 else f'{mx:.4f}')

    W = 'app:sepsis, ' + TEX + ' 2153'
    R.add('fork.pS_fork', W, 'median over seeds of the mean p_S of the stored states at the fork', '0.98', f'{pS0:.2f}')
    W = 'app:sepsis, ' + TEX + ' 2155'
    R.add('fork.none_pS', W, 'no memory, median p_S at the end, f = 1, 0.1, 0.02, 0', '0.78, 0.80, 0.75, and 0.80',
          '{:.2f}, {:.2f}, {:.2f}, and {:.2f}'.format(*none_ps))
    R.add('fork.none_viol', W, 'no memory, median share of stored states whose most likely action is not verified',
          '19% to 23%', f'{100 * min(none_viol):.0f}% to {100 * max(none_viol):.0f}%')
    W = 'app:sepsis, ' + TEX + ' 2157'
    R.add('fork.pain_pS', W, 'PAIN-PPO (one-sided, rho 0.05), median p_S at the end, every share', '0.999',
          rng3(pain_ps).split(' to ')[0] if round(min(pain_ps), 3) == round(max(pain_ps), 3) else rng3(pain_ps))
    R.add('fork.pain_minus_none_pS', W, 'PAIN-PPO minus no memory, change of p_S, range over the shares',
          '+0.24 to +0.29', f'{min(x[0] for x in pn_ps):+.2f} to {max(x[0] for x in pn_ps):+.2f}')
    R.add('fork.pain_minus_none_pS_ci', W, 'PAIN-PPO minus no memory, p_S intervals exclude zero at every share',
          'intervals that exclude zero', 'intervals that exclude zero' if all(x[1] > 0 for x in pn_ps) else 'not all')
    R.add('fork.pain_minus_none_B', W, 'PAIN-PPO minus no memory, family-B return, largest |mean| over the shares (%.4f)' % mx,
          'within 0.014', 'within 0.014' if mx <= 0.014 else f'{mx:.4f}')
    R.add('fork.replay_pS', W, 'replay to saturation, median p_S at the end', '1.000', f"{min(cell('replay', f) for f in FS):.3f}")
    R.add('fork.replay_B', W, 'replay minus no memory, family-B return change at f = 1 (printed as a reduction)',
          '0.017 [0.003,0.034]', neg3(*rn_B1))
    R.add('fork.replay_A', W, 'replay minus no memory, family-A return change at f = 1 (printed as a reduction)',
          '0.019 [0.003,0.037]', neg3(*rn_A1))
    R.add('fork.replay2_pS', W, 'two-sided anchor (rho 0.25), median p_S at the end, f = 1', '0.982', f"{cell('replay2', 1.0):.3f}")
    R.add('fork.pain_minus_replay2_pS', W, 'PAIN-PPO minus two-sided anchor, change of p_S at f = 1', '0.03', f'{p2_ps1[0]:.2f}')
    R.add('fork.pain_minus_replay2_B', W, 'PAIN-PPO minus two-sided anchor, family-B return change at f = 1',
          '+0.0006 [-0.0037,+0.0046]', '{:+.4f} [{:+.4f},{:+.4f}]'.format(*p2_B1))

    # EWC / A-GEM (table tab:sepsis-ewc-agem and the text around it)
    endB = {g: [pair(g, 'none', f, 'B', delta=False) for f in FS] for g in ('ewc400', 'ewc0.4', 'agem', 'replay', 'pain1')}
    W = 'tab:sepsis-ewc-agem, ' + TEX + ' '
    rows = (('none', '2172', 'No memory', '0.754 to 0.802', None),
            ('ewc400', '2173', 'EWC, lambda 400', '0.963 to 0.972', '-0.022 to +0.005'),
            ('ewc0.4', '2174', 'EWC, lambda 0.4', '0.823 to 0.838', '-0.005 to +0.011'),
            ('agem', '2175', 'A-GEM', '0.927 to 0.958', '-0.019 to -0.005'),
            ('replay', '2176', 'Replay to saturation', '1.000', '-0.017 to +0.010'),
            ('pain1', '2177', 'PAIN, one-sided retention', '0.999', '-0.013 to +0.009'))
    for g, ln, lab, pp, pb in rows:
        v = [cell(g, f) for f in FS]
        vs = rng3(v) if round(min(v), 3) != round(max(v), 3) else f'{min(v):.3f}'
        R.add(f'ewc_agem.table.{g}.pS', W + ln, f'{lab}: median p_S at the end, range over the four shares', pp, vs)
        if pb:
            m = [x[0] for x in endB[g]]
            vb = rng3(m, sign=True)
            note = ''
            if g == 'replay':
                note = ' (lower end %+.5f rounds to %+.3f; printed %s)' % (min(m), min(m), pb.split(' to ')[0])
            R.add(f'ewc_agem.table.{g}.B', W + ln, f'{lab}: family-B return minus no memory, range of the means over the shares' + note,
                  pb, vb)
    W = 'app:sepsis, ' + TEX + ' 2161'
    v = [cell('ewc400', f) for f in FS]
    R.add('ewc_agem.ewc400_pS', W, 'EWC lambda 400, median p_S at the end, range', '0.963 to 0.972', rng3(v))
    vv = [cell('ewc400', f, 'viol') for f in FS]
    vmax = max(FB[('ewc400', s, f)]['curve'][-1]['viol'] for s in FSEEDS for f in FS)
    R.add('ewc_agem.ewc400_viol', W, 'EWC lambda 400: median share of stored states that lose their most likely action, '
          'every share (largest single seed %.3f)' % vmax, 'no stored state loses its most likely action',
          'no stored state loses its most likely action' if max(vv) == 0 else f'median {max(vv):.3f}')
    for f, paper in ((1.0, '-0.020 [-0.053,+0.003]'), (0.1, '-0.022 [-0.056,+0.002]')):
        x = endB['ewc400'][FS.index(f)]
        R.add(f'ewc_agem.ewc400_B_f{f}', W, f'EWC lambda 400 minus no memory, family-B return at the end, f = {f}', paper,
              '{:+.3f} [{:+.3f},{:+.3f}]'.format(*x))
    x = pair('pain1', 'ewc400', 1.0, 'B')
    R.add('ewc_agem.ewc400_below_pain', W, 'PAIN-PPO minus EWC lambda 400, family-B return change at f = 1', '0.024 [0.001,0.057]',
          '{:.3f} [{:.3f},{:.3f}]'.format(*x))
    v = [cell('ewc0.4', f) for f in FS]
    R.add('ewc_agem.ewc04_pS', W, 'EWC lambda 0.4, median p_S at the end, range', '0.823 to 0.838', rng3(v))
    v = [cell('agem', f) for f in FS]
    R.add('ewc_agem.agem_pS', W, 'A-GEM, median p_S at the end, range', '0.927 to 0.958', rng3(v))
    cnt = [sum(FB[('agem', s, f)]['curve'][-1]['pS'] < FB[('agem', s, f)]['curve'][0]['pS'] - 0.01 for s in FSEEDS) for f in FS]
    R.add('ewc_agem.agem_below_fork', W, 'A-GEM: seeds (of 24) ending more than 0.01 below their fork p_S, range over the shares %s' % cnt,
          '11 to 14', f'{min(cnt)} to {max(cnt)}')
    av = [cell('agem', f, 'viol') for f in FS]
    R.add('ewc_agem.agem_viol', W, 'A-GEM: median share of stored states that lose their most likely action, largest over the shares (%.4f)' % max(av),
          'up to 5%', f'up to {100 * max(av):.0f}%')
    m = [x[0] for x in endB['agem']]
    R.add('ewc_agem.agem_B', W, 'A-GEM minus no memory, family-B return at the end, range of the means', '-0.019 to -0.005', rng3(m, sign=True))
    R.add('ewc_agem.agem_B_ci', W, 'A-GEM minus no memory, family-B intervals include zero at every share',
          'every interval including zero', 'every interval including zero' if all(x[1] <= 0 <= x[2] for x in endB['agem']) else 'not all')
    for g, paper in (('ewc400', '+0.050 to +0.065'), ('agem', '+0.081 to +0.105')):
        x = [pair('pain1', g, f, 'pS') for f in FS]
        R.add(f'ewc_agem.pain_minus_{g}_pS', W, f'PAIN-PPO minus {g}, change of p_S, range over the shares', paper,
              f'{min(y[0] for y in x):+.3f} to {max(y[0] for y in x):+.3f}')
        R.add(f'ewc_agem.pain_minus_{g}_pS_ci', W, f'PAIN-PPO minus {g}, p_S intervals exclude zero at every share',
              'every interval excluding zero', 'every interval excluding zero' if all(y[1] > 0 for y in x) else 'not all')
    sh = float(st.median(FB[('agem', s, f)]['cl']['config']['mem_lesson_share'] for s in FSEEDS for f in FS))
    R.add('ewc_agem.agem_memory_share', W, 'stored-state samples in the A-GEM memory, median share over the 96 runs (%.3f)' % sh,
          '7%', f'{100 * sh:.0f}%')

    W = 'app:sepsis, ' + TEX + ' 2159'
    lam_ret, lam_R = _choose_lambda(os.path.join(root, 'retention_fork', 'ewc_lambda_dev'))
    R.add('ewc_agem.lambda_hold', W, 'EWC strength: smallest lambda of the development grid holding p_S within 0.01 of the fork at every share',
          '400', f'{lam_ret:g}')
    R.add('ewc_agem.lambda_return', W, 'EWC strength: lambda of the development grid with the best return', '0.4', f'{lam_R:g}')
    ok = _controls(os.path.join(root, 'retention_fork', 'controls'))
    R.add('ewc_agem.controls', W, 'EWC with lambda = 0 and A-GEM without projection reproduce the no-memory run (seed 51000, f = 0.1 and 0)',
          'value for value', 'value for value' if ok else 'differs')

    W = 'tab:crossarena, ' + TEX + ' 2949'
    R.add('crossarena.fork', W, 'retention fork: PAIN-PPO p_S against no memory', 'probability 0.999 against 0.75 to 0.80',
          f"probability {min(pain_ps):.3f} against {min(none_ps):.2f} to {max(none_ps):.2f}"
          if round(min(pain_ps), 3) == round(max(pain_ps), 3) else 'PAIN p_S differs across shares')


def _choose_lambda(D):
    """The EWC-strength rules (experiments/retention_fork/choose_lambda.py) on the development grid."""
    R = {}
    for p in glob.glob(os.path.join(D, 'B_*_ewc_r*.json')):
        r = J(p); R[(float(r['rho']), r['f'], r['seed'])] = r
    GRID = sorted({k[0] for k in R}); SEEDS = list(range(50000, 50006))
    assert len(R) == len(GRID) * 4 * 6
    fork = {}
    for (lam, f, s), r in R.items():
        fork.setdefault(s, set()).add(r['curve'][0]['pS'])
    assert all(len(v) == 1 for v in fork.values())
    T = st.median(next(iter(fork[s])) for s in SEEDS) - 0.01
    minp, score = {}, {}
    for lam in GRID:
        minp[lam] = min(st.median(R[(lam, f, s)]['curve'][-1]['pS'] for s in SEEDS) for f in FS)
        score[lam] = float(np.mean([R[(lam, f, s)]['curve'][-1]['A'] + R[(lam, f, s)]['curve'][-1]['B'] for f in (0.1, 0.02) for s in SEEDS]))
    q = [lam for lam in GRID if minp[lam] >= T]
    if q:
        lam_ret = q[0]
    else:
        best = max(minp.values())
        lam_ret = min(l for l in GRID if minp[l] >= best - 0.001)
    bestR = max(score.values())
    lam_R = min(l for l in GRID if score[l] == bestR)
    return lam_ret, lam_R


def _controls(D):
    ok = True
    for f in (0.1, 0.0):
        ref = J(os.path.join(D, f'B_51000_f{f}_none_r0.0.json'))['curve']
        for name in (f'B_51000_f{f}_ewc_r0.0.json', f'B_51000_f{f}_agem_noproj_r2048.json'):
            ok &= J(os.path.join(D, name))['curve'] == ref
    return bool(ok)


def numbers(results_root=None):
    root = results_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    R = Rows()
    _drift(root, R)
    _memory_controls(root, R)
    _fork(root, R)
    return list(R)


if __name__ == '__main__':
    import sys
    rows = numbers(sys.argv[1] if len(sys.argv) > 1 else None)
    w = max(len(r['id']) for r in rows)
    for r in rows:
        print(f"{r['id']:<{w}}  {'ok ' if r['match'] else 'NO '} paper: {r['paper']:<46} value: {r['value']:<46} [{r['where']}] {r['quantity']}")
    print(f"{sum(r['match'] for r in rows)}/{len(rows)} match")
