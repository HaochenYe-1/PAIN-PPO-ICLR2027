# -*- coding: utf-8 -*-
"""Sepsis simulator: main result, controls, lambda dial, follow-ups, policy-class ceiling and memory size.

Reads (numpy, scipy and the standard library only):
  results/main_results/seg/<tag>_<seed>.json     main runs (backbone 'none' and the PAIN-PPO arms of the same seed)
  results/main_results/lambda_calibration.json   avoidable share and mortality of the calibration policy
  results/seed_blocks/reference/                 seeds 40000-40015: backbone and PAIN-PPO at the standard budget
  results/policy_class_ceiling/                  greedy key-wise search over deterministic 144-key policies

Statistics: gain = arm minus same-seed backbone, mean return over the 1,500 evaluation tapes after 1,600 updates.
Mean and 95% interval = seed bootstrap of the mean (20,000 resamples, RandomState(0), percentile). The three lambda
levels of S1 share seeds and are averaged within seed before pooling (96 seed clusters). The bootstrap resamples the
seeds in the order the runs were collected (SEED_ORDER); the order changes only the resampling stream.

    python3 recompute/main_results.py
"""
import glob
import json
import os
import statistics as st
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

import numpy as np
from scipy import stats

SEGS = ['S1_lam0.25', 'S1_lam0.57', 'S1_lam0.81', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
SEED_ORDER = {
    'S1_lam0.25': [11004, 11002, 11003, 11001, 11000, 11005, 11007, 11008, 11006, 11009, 11011, 11010, 11012, 11013, 11014, 11015],
    'S1_lam0.57': [11004, 11002, 11000, 11003, 11001, 11005, 11007, 11006, 11008, 11009, 11010, 11011, 11012, 11013, 11014, 11015],
    'S1_lam0.81': [11002, 11001, 11003, 11004, 11000, 11005, 11006, 11008, 11009, 11007, 11010, 11012, 11011, 11014, 11013, 11015],
    'S2': [13000, 13001, 13004, 13002, 13003, 13005, 13006, 13007, 13008, 13009, 13010, 13011, 13014, 13012, 13013, 13015],
    'S3': [14003, 14004, 14000, 14001, 14002, 14005, 14007, 14006, 14008, 14009, 14010, 14014, 14012, 14011, 14013, 14015],
    'S4': [21002, 21000, 21004, 21003, 21001, 21005, 21007, 21008, 21006, 21009, 21010, 21011],
    'S5': [28004, 28001, 28000, 28002, 28003, 28008, 28007, 28005, 28006, 28009, 28010, 28011],
    'S6': [29000, 29002, 29001, 29004, 29003, 29005, 29006, 29009, 29007, 29008, 29011, 29010],
    'S7': [34005, 34002, 34000, 34003, 34004, 34001, 34006, 34009, 34008, 34010, 34011, 34007],
    'lam1': [18000, 18004, 18001, 18002, 18003, 18009, 18006, 18005, 18008, 18007, 18010, 18011],
}
REF = list(range(40000, 40016))
OBS = list(range(41000, 41016))
COLLAPSE_MID, COLLAPSE_END = -0.03, -0.10   # identifies the S2 observational-association run that collapses late
# per-segment gains plotted in fig:sepsis (values of the figure source)
FIG_SEGMENTS = {'S1_lam0.25': '+0.0380 [+0.0156,+0.0637]', 'S1_lam0.57': '+0.0263 [+0.0153,+0.0369]',
                'S1_lam0.81': '+0.0128 [+0.0057,+0.0202]', 'S2': '+0.0205 [-0.0035,+0.0464]', 'S3': '+0.0490 [+0.0291,+0.0705]',
                'S4': '+0.0345 [+0.0084,+0.0644]', 'S5': '+0.0437 [+0.0238,+0.0630]', 'S6': '+0.0265 [+0.0113,+0.0438]',
                'S7': '+0.0483 [+0.0156,+0.0862]'}


def ci(x, B=20000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(x):
    x = np.asarray(x, float)
    return dict(n=len(x), mean=float(x.mean()), ci=ci(x), pos=int((x > 0).sum()), neg=int((x < 0).sum()))


def f4(d):
    return f"{d['mean']:+.4f} [{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}]"


def half_up(fr, nd):
    """Round an exact fraction half up (the paper rounds the exact calibration ratios this way)."""
    q = Decimal(1).scaleb(-nd)
    return str((Decimal(fr.numerator) / Decimal(fr.denominator)).quantize(q, rounding=ROUND_HALF_UP))


def numbers(results_root=None):
    root = results_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    J = lambda p: json.load(open(p))

    def seg(tag):
        out = {}
        for p in glob.glob(os.path.join(root, 'main_results', 'seg', f'{tag}_*.json')):
            r = J(p)
            out[r['seed']] = r
        return out

    def ret(r, arm):
        return r['arms'][arm]['eval']['mean_return']

    def death(r, arm):
        return r['arms'][arm]['eval']['death_rate']

    rows = []

    def add(id_, where, quantity, paper, value):
        rows.append(dict(id=id_, where=where, quantity=quantity, paper=paper, value=value, match=paper == value))

    MY = {t: seg(t) for t in SEGS + ['lam1']}
    for t in MY:
        assert sorted(MY[t]) == sorted(SEED_ORDER[t]), (t, sorted(MY[t]))

    # ---------------- main result: nine segments and 96 seed clusters ----------------
    segs, cl = {}, defaultdict(list)
    for t in SEGS:
        g = np.array([ret(MY[t][s], 'pain_final') - ret(MY[t][s], 'none') for s in SEED_ORDER[t]])
        for s, v in zip(SEED_ORDER[t], g):
            cl[s].append(v)
        segs[t] = summ(g)
    x = np.array([np.mean(v) for v in cl.values()])
    pooled = summ(x)
    wil = float(stats.wilcoxon(x).pvalue)
    add('pooled_n', 'Uncertainty paragraph (Sec. statistics)', 'number of seed clusters in the sepsis simulator',
        '96 seed clusters', f'{len(x)} seed clusters')
    add('pooled_gain', 'app:sepsis Results', 'PAIN minus backbone, pooled over seed clusters',
        '+0.0350 [+0.0264,+0.0442]', f4(pooled))
    add('pooled_pos', 'app:sepsis Results', 'positive clusters', '73 of 96', f"{pooled['pos']} of {len(x)}")
    add('pooled_wilcoxon', 'app:sepsis Results', 'Wilcoxon signed-rank p over clusters', 'p=3.7e-11', f'p={wil:.1e}')
    n_excl = sum(1 for t in SEGS if segs[t]['ci'][0] > 0 or segs[t]['ci'][1] < 0)
    words = {7: 'Seven', 8: 'Eight', 9: 'Nine'}
    add('segments_excluding_zero', 'app:sepsis Results / fig:sepsis', 'per-segment intervals that exclude zero',
        'Eight of the nine', f'{words.get(n_excl, n_excl)} of the {words.get(len(SEGS), len(SEGS)).lower()}')
    for t in SEGS:
        add(f'segment_{t}', 'fig:sepsis (plotted; value of the figure source)', f'gain of segment {t}', FIG_SEGMENTS[t], f4(segs[t]))

    # lambda ladder
    lad = [segs[t]['mean'] for t in ('S1_lam0.25', 'S1_lam0.57', 'S1_lam0.81')]
    add('ladder', 'app:sepsis (lambda dial)', 'per-level gains of S1 at lambda 0.25 / 0.57 / 0.81',
        '+0.0380, +0.0263, +0.0128', ', '.join(f'{v:+.4f}' for v in lad))
    add('ladder_monotone', 'app:sepsis (lambda dial)', 'gains fall with the avoidable share', 'fall',
        'fall' if lad[0] > lad[1] > lad[2] > 0 else 'do not fall')

    # lambda = 1 control
    neg = MY['lam1']
    S = SEED_ORDER['lam1']
    zero = sum(1 for s in S if neg[s]['n_lesson_cf'] == 0)
    ident = sum(1 for s in S if neg[s]['arms']['pain_final']['eval'] == neg[s]['arms']['none']['eval']
                and neg[s]['arms']['pain_final']['ckpt'] == neg[s]['arms']['none']['ckpt'])
    gains0 = {ret(neg[s], 'pain_final') - ret(neg[s], 'none') for s in S}
    add('lam1_no_lesson', 'app:sepsis Results', 'lambda = 1: seeds with no admitted lesson', '12 of 12', f'{zero} of {len(S)}')
    add('lam1_identical', 'app:sepsis Results', 'lambda = 1: final policy evaluation bit-identical to the backbone',
        'bit-identical (12 of 12)', f'bit-identical ({ident} of {len(S)})')
    g0 = 'exactly zero' if gains0 == {0.0} else str(sorted(gains0))
    add('lam1_gain', 'app:sepsis Results; Sec. sepsis', 'lambda = 1: gain over the backbone', 'exactly zero', g0)
    add('lam1_table', 'tab:ablation-map', 'no avoidable failure (lambda = 1)', 'nothing admitted, gain 0',
        'nothing admitted, gain 0' if zero == len(S) and gains0 == {0.0} else 'differs')

    # oracle
    S = SEED_ORDER['S4']
    gp = np.array([ret(MY['S4'][s], 'pain_final') - ret(MY['S4'][s], 'none') for s in S])
    go = np.array([ret(MY['S4'][s], 'oracle_final') - ret(MY['S4'][s], 'none') for s in S])
    ratio = f'{100 * gp.mean() / go.mean():.0f}%'
    add('oracle_share', 'Sec. sepsis; app:sepsis Results', 'PAIN gain as a share of the oracle gain (S4, 12 seeds)', '88%', ratio)
    om = summ(go - gp)
    add('oracle_minus_pain', 'Sec. sepsis (not printed; supports the 88% statement)', 'oracle minus PAIN (S4)',
        '+0.0048 [-0.0066,+0.0169]', f4(om))

    # observational association
    obs = {}
    for t in ('S2', 'S3'):
        S = SEED_ORDER[t]
        o = np.array([ret(MY[t][s], 'obs_assoc_final') - ret(MY[t][s], 'none') for s in S])
        p = np.array([ret(MY[t][s], 'pain_final') - ret(MY[t][s], 'none') for s in S])
        obs[t] = dict(o=summ(o), p=summ(p), pmo=summ(p - o), raw=dict(zip(S, o)))
    add('obs_gain', 'app:sepsis Results', 'observational association minus backbone, S2 and S3',
        '-0.0180 [-0.0500,+0.0033] and +0.0032 [-0.0085,+0.0173]', f"{f4(obs['S2']['o'])} and {f4(obs['S3']['o'])}")
    add('obs_gain_table', 'tab:ablation-map', 'observational association, 2 segments', '-0.0180, +0.0032',
        f"{obs['S2']['o']['mean']:+.4f}, {obs['S3']['o']['mean']:+.4f}")
    add('obs_pain_table', 'tab:ablation-map; app:sepsis Results', 'PAIN-PPO on the same 2 segments', '+0.0205, +0.0490',
        f"{obs['S2']['p']['mean']:+.4f}, {obs['S3']['p']['mean']:+.4f}")
    inc0 = all(obs[t]['o']['ci'][0] <= 0 <= obs[t]['o']['ci'][1] for t in obs)
    add('obs_ci_zero', 'Sec. sepsis', 'observational-association intervals include zero', 'the interval includes zero',
        'the interval includes zero' if inc0 else 'an interval excludes zero')
    add('obs_lead', 'app:sepsis Results', 'PAIN minus observational association, S2 and S3',
        '+0.0385 [+0.0055,+0.0798] and +0.0458 [+0.0288,+0.0652]', f"{f4(obs['S2']['pmo'])} and {f4(obs['S3']['pmo'])}")
    add('obs_lead_rounded', 'Sec. sepsis', 'PAIN-PPO lead over observational association (rounded)', '+0.039 and +0.046',
        f"{obs['S2']['pmo']['mean']:+.3f} and {obs['S3']['pmo']['mean']:+.3f}")
    raw2 = obs['S2']['raw']
    S = SEED_ORDER['S2']
    mid = {s: MY['S2'][s]['arms']['obs_assoc_final']['ckpt']['800'] - MY['S2'][s]['arms']['none']['ckpt']['800'] for s in S}
    coll = [s for s in S if mid[s] > COLLAPSE_MID and raw2[s] < COLLAPSE_END]
    add('obs_collapse', 'app:sepsis Results', 'S2 observational-association arms that collapse in the second half '
        f'(gain > {COLLAPSE_MID} at update 800, < {COLLAPSE_END} at the end): seeds {coll}',
        'one of the 16', f"{'one' if len(coll) == 1 else len(coll)} of the {len(S)}")
    add('obs_without_collapse', 'app:sepsis Results', 'S2 observational association without the collapsed run', '-0.0044',
        f"{np.mean([raw2[s] for s in S if s not in coll]):+.4f}")

    # mortality, S1-S3 at lambda 0.25
    tl = ('S1_lam0.25', 'S2', 'S3')
    dm = np.array([100 * (death(MY[t][s], 'pain_final') - death(MY[t][s], 'none')) for t in tl for s in SEED_ORDER[t]])
    base_d = np.mean([death(MY[t][s], 'none') for t in tl for s in SEED_ORDER[t]])
    fin_d = np.mean([death(MY[t][s], 'pain_final') for t in tl for s in SEED_ORDER[t]])
    sd = summ(dm)
    add('mortality_levels', 'app:sepsis Results', 'mortality backbone -> PAIN (S1-S3, lambda 0.25, 48 seeds)',
        '43.0% to 41.4%', f'{100 * base_d:.1f}% to {100 * fin_d:.1f}%')
    add('mortality_diff', 'app:sepsis Results', 'mortality change, percentage points', '-1.65 [-2.64,-0.73]',
        f"{sd['mean']:.2f} [{sd['ci'][0]:.2f},{sd['ci'][1]:.2f}]")
    add('mortality_wilcoxon', 'app:sepsis Results', 'mortality change, Wilcoxon p', 'p=0.0004',
        f'p={float(stats.wilcoxon(dm).pvalue):.4f}')
    add('mortality_down', 'app:sepsis Results', 'seeds on which mortality falls', '30 of the 48',
        f'{int((dm < 0).sum())} of the {len(dm)}')

    # lambda calibration
    cal = J(os.path.join(root, 'main_results', 'lambda_calibration.json'))
    c2 = sorted([c for c in cal['cells'] if c['seed'] == 90002], key=lambda c: c['lam'])
    add('lambda_grid', 'app:sepsis (lambda dial)', 'lambda grid', '0.25, 0.57, 0.81, 0.94, 0.975',
        ', '.join(f"{c['lam']:g}" for c in c2))
    add('avoidable_shares', 'app:sepsis (lambda dial)', 'avoidable share of deaths under the calibration policy (seed 90002)',
        '0.80, 0.61, 0.38, 0.18, 0.11', ', '.join(half_up(Fraction(c['n_avoidable'], c['n_death']), 2) for c in c2))
    add('calibration_mortality', 'app:sepsis (lambda dial)', 'mortality under the calibration policy, first and last grid level',
        '0.41 to 0.80', f"{half_up(Fraction(c2[0]['n_death'], c2[0]['n_tapes']), 2)} to "
                         f"{half_up(Fraction(c2[-1]['n_death'], c2[-1]['n_tapes']), 2)}")

    # verification cost
    ncf = [MY[t][s]['n_cf'] for t in SEGS for s in MY[t]]
    med = st.median(ncf)
    add('replays', 'tab:verification-cost', f'verification replays per run, median over the {len(ncf)} main runs (median {med:,.0f})',
        'about 380,000 replays', f'about {int(round(med, -4)):,} replays')

    # memory size, S7 (confirmatory seeds)
    S = SEED_ORDER['S7']
    les = [MY['S7'][s]['n_lesson_cf'] for s in S]
    add('memory_median', 'Sec. memory size (sepsis)', 'median entries per seed, 12 confirmatory seeds', 'median of 17 entries per seed (3 to 21)',
        f'median of {st.median(les):g} entries per seed ({min(les)} to {max(les)})')
    sh = [MY['S7'][s]['arms']['pain_final']['tel']['share_median'] for s in S]
    tb = [MY['S7'][s]['arms']['pain_final']['teach_batches'] for s in S]
    add('memory_share', 'Sec. memory size (sepsis)', 'teaching share, median over seeds of the per-call median', 'about 5%',
        f'about {100 * st.median(sh):.0f}%')
    add('memory_every_update', 'Sec. memory size (sepsis)', 'teaching term acts on every one of the 1,600 updates',
        'on every update', 'on every update' if all(v == 1600 for v in tb) else f'{min(tb)} of 1600')

    # ---------------- follow-ups ----------------
    ref_none = {s: J(os.path.join(root, 'seed_blocks', 'reference', f'none_{s}.json')) for s in REF}
    ref_pain = {s: J(os.path.join(root, 'seed_blocks', 'reference', f'pain_r0.05_{s}.json')) for s in REF}
    lvl = np.array([ref_none[s]['train']['eval']['mean_return'] for s in REF])
    g_std = np.array([ref_pain[s]['train']['eval']['mean_return'] - ref_none[s]['train']['eval']['mean_return'] for s in REF])
    B6 = seg('budget_6000')
    g_both = np.array([ret(B6[s], 'pain_final') - ret(B6[s], 'none') for s in REF])
    for s in REF:   # the backbone of the budget runs is the same run as the reference backbone
        assert B6[s]['arms']['none']['eval'] == ref_none[s]['train']['eval'], s
    OP, OF = seg('obs_proj'), seg('obs_full')
    g_proj = np.array([ret(OP[s], 'pain_final') - ret(OP[s], 'none') for s in OBS])
    g_full = np.array([ret(OF[s], 'pain_final') - ret(OF[s], 'none') for s in OBS])
    for nm, x_, paper, pos in (('budget_standard', g_std, '+0.0449 [+0.0250,+0.0671]', '13/16'),
                               ('budget_4x', g_both, '+0.0417 [+0.0178,+0.0663]', '13/16'),
                               ('obs_projection', g_proj, '+0.0246 [-0.0004,+0.0457]', '14/16'),
                               ('obs_full', g_full, '+0.0166 [+0.0059,+0.0283]', '13/16')):
        d = summ(x_)
        add(nm, 'tab:sepsis-followup', f'gain over backbone, {nm}', paper, f4(d))
        add(nm + '_pos', 'tab:sepsis-followup', f'positive seeds, {nm}', pos, f"{d['pos']}/{d['n']}")
    add('crossarena_sepsis', 'tab:crossarena', 'sepsis main entry, standard budget (16 seeds)', '+0.0449 (16 seeds)',
        f'{g_std.mean():+.4f} ({len(g_std)} seeds)')
    les_std = st.median(ref_pain[s]['n_lesson'] for s in REF)
    les_both = st.median(B6[s]['n_lesson_cf'] for s in REF)
    add('budget_lessons', 'app:sepsis follow-ups', 'median admitted lessons, standard -> 4x budget', 'from 16 to 24.5',
        f'from {les_std:g} to {les_both:g}')
    dd = summ(g_both - g_std)
    add('budget_unchanged', 'app:sepsis follow-ups', f'4x minus standard on the same seeds {f4(dd)}: interval includes zero',
        'leaves the gain unchanged', 'leaves the gain unchanged' if dd['ci'][0] <= 0 <= dd['ci'][1] else 'changes the gain')
    add('full_obs_backbone', 'app:sepsis follow-ups', 'backbone mean return with the full 720-state observation', '-0.032',
        f"{np.mean([ret(OF[s], 'none') for s in OBS]):.3f}")
    add('full_obs_text', 'app:sepsis follow-ups', 'full vs projected observation gain', '+0.0166 [+0.0059,+0.0283] against +0.0246',
        f'{f4(summ(g_full))} against {g_proj.mean():+.4f}')

    # policy-class ceiling
    ce = []
    for p in sorted(glob.glob(os.path.join(root, 'policy_class_ceiling', 'ceiling_proj_*.json'))):
        c = J(p)
        s = c['seed']
        ce.append((s, c['final_out'][0], ref_pain[s]['train']['eval']['mean_return']))
    gr = [c for _, c, _ in ce]
    add('ceiling_n', 'app:sepsis follow-ups', 'seeds of the greedy search', 'eight seeds', f"{'eight' if len(ce) == 8 else len(ce)} seeds")
    add('ceiling_range', 'app:sepsis follow-ups', 'held-out return of the greedy search, range', '-0.120 to -0.147',
        f'{max(gr):.3f} to {min(gr):.3f}')
    add('ceiling_gap_max', 'app:sepsis follow-ups', 'max |PAIN - greedy search| over the eight seeds', 'within 0.05',
        f'within {max(abs(p - c) for _, c, p in ce):.2f}')
    add('ceiling_gap_mean', 'app:sepsis follow-ups', 'mean PAIN minus greedy search', '-0.016 on average',
        f'{np.mean([p - c for _, c, p in ce]):.3f} on average')
    add('level_corr', 'app:sepsis follow-ups', 'correlation of the gain with the backbone level (16 seeds)', '-0.85',
        f'{np.corrcoef(lvl, g_std)[0, 1]:.2f}')
    add('level_range', 'app:sepsis follow-ups', 'backbone level range (16 seeds)', '-0.118 to -0.257',
        f'{lvl.max():.3f} to {lvl.min():.3f}')
    return rows


def main():
    rows = numbers()
    w = max(len(r['id']) for r in rows)
    for r in rows:
        print(f"{'OK ' if r['match'] else 'XX '} {r['id']:<{w}}  paper: {r['paper']:<45}  recomputed: {r['value']}   [{r['where']}]")
    print(f"# {sum(r['match'] for r in rows)}/{len(rows)} match")


if __name__ == '__main__':
    main()
