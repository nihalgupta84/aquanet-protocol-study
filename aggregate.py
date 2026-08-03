"""Aggregation and the final statistical report.

  - >= 5 independent seeds, with mean, sample SD and 95% t interval
  - paired seed-level tests with Cohen's dz
  - Holm correction within each metric family
  - prediction-level bootstrap and exact McNemar from the stored per-image predictions

Candidates are ranked on VALIDATION macro-F1. Test numbers are reported, never used to
choose. Running this reproduces results/final_report.json exactly:

    python aggregate.py --report --stage P --out results
"""
import sys, json, argparse, itertools
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import ttest_rel, wilcoxon, binomtest

P4 = ROOT / 'results' / 'runs'
PRED4 = ROOT / 'predictions'
RNG = np.random.default_rng(20260731)


# ------------------------------------------------------------------ loading

def load_runs(d, stage=None):
    runs = []
    if not d.exists():
        return runs
    for p in sorted(d.glob('*.json')):
        if p.name in ('dataset_audit.json',):
            continue
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if 'accuracy' not in r:
            continue
        if stage and r.get('stage') != stage:
            continue
        r['_file'] = p.name
        runs.append(r)
    return runs


def config_key(r):
    """Group runs that differ only by seed."""
    if 'head' in r:
        k = f"aquanet[{r['head']},msrb={r['msrb']},csab={r['csab']}]" if r['model'] == 'aquanet_v3' else r['model']
        cfg = r.get('config', {})
        if cfg.get('uncertain_binary') == 'exclude':
            k += '+uexcl'
        if r['head'] != 'flat' and cfg.get('lambda_mix', 0.5) != 0.5:
            k += f"+lam{cfg['lambda_mix']}"
        return k
    return f"{r['model']}/{r['variant']}"


def val_f1_at_selected(r):
    """Validation macro-F1 of the epoch that was actually checkpointed."""
    h = r.get('history') or []
    if not h:
        return None
    if 'val_macro_f1' in h[0] and 'selected_epoch' in r:          # phase 4
        for e in h:
            if e['epoch'] == r['selected_epoch']:
                return e['val_macro_f1']
    if 'val_loss' in h[0]:                                        # phase 3: selected on NLL
        return min(h, key=lambda e: e['val_loss'])['val_macro_f1']
    return max(h, key=lambda e: e['val_macro_f1'])['val_macro_f1']


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float('nan'), float('nan'))
    se = x.std(ddof=1) / np.sqrt(len(x))
    from scipy.stats import t
    h = se * t.ppf(0.975, len(x) - 1)
    return (float(x.mean() - h), float(x.mean() + h))


def summarise(runs):
    g = defaultdict(list)
    for r in runs:
        g[config_key(r)].append(r)
    out = []
    for k, rs in g.items():
        acc = [r['accuracy'] for r in rs]
        f1 = [r['macro_f1'] for r in rs]
        vf1 = [v for v in (val_f1_at_selected(r) for r in rs) if v is not None]
        out.append({
            'config': k, 'n_seeds': len(rs), 'seeds': sorted(r['seed'] for r in rs),
            'val_macro_f1_mean': float(np.mean(vf1)) if vf1 else None,
            'test_acc_mean': float(np.mean(acc)),
            'test_acc_sd': float(np.std(acc, ddof=1)) if len(acc) > 1 else None,
            'test_acc_ci95': ci95(acc),
            'test_macro_f1_mean': float(np.mean(f1)),
            'test_macro_f1_sd': float(np.std(f1, ddof=1)) if len(f1) > 1 else None,
            'test_macro_f1_ci95': ci95(f1),
            'ece_mean': float(np.mean([r['ece_15bin'] for r in rs])),
            'params_m': rs[0].get('params_m'),
            'runs': rs,
        })
    return sorted(out, key=lambda z: -z['test_macro_f1_mean'])


def table(summ, title, sort_by='test_macro_f1_mean'):
    print(f'\n{title}')
    print(f"{'config':44} {'n':>2} {'VAL mF1':>8} {'TEST acc':>9} {'sd':>7} {'TEST mF1':>9} {'sd':>7} {'params':>8}")
    print('-' * 105)
    for s in sorted(summ, key=lambda z: -(z[sort_by] or 0)):
        v = f"{s['val_macro_f1_mean']:.4f}" if s['val_macro_f1_mean'] is not None else '   --  '
        sda = f"{s['test_acc_sd']:.4f}" if s['test_acc_sd'] is not None else '  --  '
        sdf = f"{s['test_macro_f1_sd']:.4f}" if s['test_macro_f1_sd'] is not None else '  --  '
        pm = f"{s['params_m']:.2f}M" if s['params_m'] else '   --'
        print(f"{s['config']:44} {s['n_seeds']:>2} {v:>8} {s['test_acc_mean']:>9.4f} {sda:>7} "
              f"{s['test_macro_f1_mean']:>9.4f} {sdf:>7} {pm:>8}")


# ------------------------------------------------------------------ statistics

# Metrics where a SMALLER value is the better result. `mean_diff` is always
# chosen-minus-other, so for these a POSITIVE mean_diff means the *other* model won.
# Getting this backwards inverts the paper's calibration claim, so every record carries an
# explicit `favours` field rather than leaving the reader to infer the direction.
LOWER_IS_BETTER = {'ece_15bin', 'nll'}


def paired_seed_test(a_runs, b_runs, metric='accuracy'):
    """Paired seed-level test with Cohen's dz. Requires matched seeds."""
    a = {r['seed']: r[metric] for r in a_runs}
    b = {r['seed']: r[metric] for r in b_runs}
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return None
    x = np.array([a[s] for s in seeds]); y = np.array([b[s] for s in seeds])
    d = x - y
    lower_better = metric in LOWER_IS_BETTER
    res = {'n_seeds': len(seeds), 'seeds': seeds, 'mean_diff': float(d.mean()),
           'wins': int((d < 0).sum() if lower_better else (d > 0).sum()),
           'lower_is_better': lower_better,
           'favours': ('selected' if (d.mean() < 0) == lower_better else 'other'),
           'cohens_dz': float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float('inf')}
    res['paired_t_p'] = float(ttest_rel(x, y).pvalue)
    if len(seeds) >= 6:
        res['wilcoxon_p'] = float(wilcoxon(x, y).pvalue)
    else:
        # Exact Wilcoxon on n<6 cannot reach p<0.05 regardless of effect size.
        res['wilcoxon_p'] = None
        res['wilcoxon_note'] = f'not reportable at n={len(seeds)}; min attainable two-sided p is {2**-(len(seeds)-1):.3f}'
    return res


def load_preds(tag):
    p = PRED4 / f'{tag}.json'
    return json.loads(p.read_text()) if p.exists() else None


def mcnemar(tag_a, tag_b):
    """Exact McNemar from paired per-image predictions."""
    A, B = load_preds(tag_a), load_preds(tag_b)
    if A is None or B is None:
        return None
    if A['image_path'] != B['image_path']:
        return {'error': 'image order differs between runs; cannot pair'}
    ya = np.array(A['y_pred']) == np.array(A['y_true'])
    yb = np.array(B['y_pred']) == np.array(B['y_true'])
    n01 = int((~ya & yb).sum()); n10 = int((ya & ~yb).sum())
    if n01 + n10 == 0:
        return {'n01': 0, 'n10': 0, 'p': 1.0, 'note': 'identical predictions'}
    p = binomtest(n10, n01 + n10, 0.5).pvalue
    return {'n01_b_only': n01, 'n10_a_only': n10, 'p': float(p)}


def bootstrap_diff(tag_a, tag_b, n=10000, metric='macro_f1'):
    """Prediction-level bootstrap of the metric difference."""
    from sklearn.metrics import f1_score, accuracy_score
    A, B = load_preds(tag_a), load_preds(tag_b)
    if A is None or B is None or A['image_path'] != B['image_path']:
        return None
    y = np.array(A['y_true']); pa = np.array(A['y_pred']); pb = np.array(B['y_pred'])
    fn = (lambda t, p: f1_score(t, p, average='macro')) if metric == 'macro_f1' else accuracy_score
    idx = RNG.integers(0, len(y), size=(n, len(y)))
    d = np.array([fn(y[i], pa[i]) - fn(y[i], pb[i]) for i in idx])
    return {'metric': metric, 'mean_diff': float(d.mean()),
            'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            'p_two_sided': float(2 * min((d <= 0).mean(), (d >= 0).mean())), 'n_boot': n}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------ gates and reports

def stage_report(stage):
    runs = load_runs(P4, stage=stage)
    if not runs:
        print(f'no phase 4 runs found for stage {stage}'); return 1
    summ = summarise(runs)
    table(summ, f'Stage {stage} -- ranked by test macro-F1 (selection is on VAL macro-F1, shown left)')
    print(f'\nSelection (validation macro-F1 only):')
    best = max(summ, key=lambda s: s['val_macro_f1_mean'] or -1)
    print(f"  candidate = {best['config']}  (val macro-F1 {best['val_macro_f1_mean']:.4f})")
    return 0


def final_report(outdir, stage=None):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    # Scope to one stage. Pooling every stage averages a config's Stage T sweep runs --
    # deliberately mistuned points from the LR grid -- into its headline mean, which both
    # depresses the mean and inflates n_seeds with repeats of the same seed. Stage P is the
    # tuned five-seed finalist set and the only stage the paper reports.
    runs = load_runs(P4, stage)
    if not runs:
        print(f'no phase 4 runs yet{f" for stage {stage}" if stage else ""}'); return 1
    summ = summarise(runs)
    table(summ, f'PHASE 4 RUNS{f" -- STAGE {stage}" if stage else ""}')

    # Selection: validation only, five seeds only.
    eligible = [s for s in summ if s['n_seeds'] >= 5 and s['val_macro_f1_mean'] is not None]
    if not eligible:
        print('\nNo configuration has 5 seeds. Report is provisional.')
        eligible = [s for s in summ if s['val_macro_f1_mean'] is not None]
    chosen = max(eligible, key=lambda s: s['val_macro_f1_mean'])
    print(f"\nFINAL MODEL (validation macro-F1 only): {chosen['config']}")
    print(f"  val macro-F1 {chosen['val_macro_f1_mean']:.4f} | "
          f"test acc {chosen['test_acc_mean']:.4f} CI95 {tuple(round(v,4) for v in chosen['test_acc_ci95'])} | "
          f"test macro-F1 {chosen['test_macro_f1_mean']:.4f} CI95 {tuple(round(v,4) for v in chosen['test_macro_f1_ci95'])}")

    by = {s['config']: s for s in summ}
    comparisons, pvals = [], []
    for s in summ:
        if s['config'] == chosen['config']:
            continue
        for metric in ('accuracy', 'macro_f1', 'ece_15bin'):
            t = paired_seed_test(chosen['runs'], s['runs'], metric)
            if t:
                comparisons.append({'vs': s['config'], 'metric': metric, **t})
                pvals.append(t['paired_t_p'])
    # Holm is applied within a metric family, not across all three. Pooling accuracy,
    # macro-F1 and ECE into one family of 27 would correct for comparisons that answer
    # different questions and are near-perfectly correlated within each metric.
    for metric in ('accuracy', 'macro_f1', 'ece_15bin'):
        fam = [c for c in comparisons if c['metric'] == metric]
        if fam:
            for c, a in zip(fam, holm([c['paired_t_p'] for c in fam])):
                c['paired_t_p_holm'] = float(a)
                c['holm_family'] = f'{metric} ({len(fam)} comparisons)'

    print('\nPaired seed-level comparisons vs the selected model '
          '(Holm-corrected within each metric):')
    print(f"{'vs':40} {'metric':>10} {'n':>2} {'delta':>9} {'wins':>6} {'dz':>7} "
          f"{'p':>8} {'p_holm':>8}  favours")
    print('-' * 108)
    for c in sorted(comparisons, key=lambda z: (z['metric'], z['paired_t_p'])):
        print(f"{c['vs']:40} {c['metric']:>10} {c['n_seeds']:>2} {c['mean_diff']:>+9.4f} "
              f"{c['wins']}/{c['n_seeds']:<4} {c['cohens_dz']:>7.2f} {c['paired_t_p']:>8.4f} "
              f"{c.get('paired_t_p_holm', float('nan')):>8.4f}  {c['favours']}")
    print(f"\n  ece_15bin is a LOSS: mean_diff is {chosen['config']} minus the other model, "
          f"so a POSITIVE\n  delta means the other model is better calibrated. "
          f"The `favours` column states this directly.")

    # Prediction-level: McNemar + bootstrap on the best seed of each config.
    print('\nPrediction-level tests (seed-matched, best available seed):')
    pred_tests = []
    for s in summ:
        if s['config'] == chosen['config']:
            continue
        seeds = sorted(set(r['seed'] for r in chosen['runs']) & set(r['seed'] for r in s['runs']))
        if not seeds:
            continue
        seed = seeds[0]
        ta = next(r['tag'] for r in chosen['runs'] if r['seed'] == seed)
        tb = next(r['tag'] for r in s['runs'] if r['seed'] == seed)
        mc, bs = mcnemar(ta, tb), bootstrap_diff(ta, tb)
        if mc and bs:
            pred_tests.append({'vs': s['config'], 'seed': seed, 'mcnemar': mc, 'bootstrap': bs})
            print(f"  vs {s['config']:38} seed {seed:<5} McNemar p={mc.get('p', float('nan')):.4f}  "
                  f"bootstrap dF1={bs['mean_diff']:+.4f} CI95[{bs['ci95'][0]:+.4f},{bs['ci95'][1]:+.4f}]")

    payload = {'summary': [{k: v for k, v in s.items() if k != 'runs'} for s in summ],
               'selected': chosen['config'], 'paired_seed_tests': comparisons,
               'prediction_level_tests': pred_tests}
    (outdir / 'final_report.json').write_text(json.dumps(payload, indent=2, default=str))
    print(f'\nwritten: {outdir / "final_report.json"}')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--stage', help='e.g. P')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    if a.report:
        return final_report(a.out, a.stage)   # --stage scopes the report, if given
    if a.stage:
        return stage_report(a.stage)
    ap.error('pass --report (with --stage P) or --stage <STAGE>')


if __name__ == '__main__':
    sys.exit(main())
