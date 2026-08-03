#!/usr/bin/env python3
"""Run the classical baseline benchmark.

Same splits, same class weighting and the same six-trial tuning budget the deep models
received in Stage T, selected on validation macro-F1 only. Needs the images.

    python scripts/classical_benchmark.py --out results/classical.json
"""
import sys, json, argparse, time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aquanet.models.classical import (CLASSES, SEEDS, split_index, extract, grids,
                                      fit_predict, FEATURE_DIM)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/classical.json')
    ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args()

    print('indexing splits')
    tr_p, ytr = split_index('train')
    va_p, yva = split_index('val')
    te_p, yte = split_index('test')
    print(f'  train {len(ytr)}  val {len(yva)}  test {len(yte)}')
    assert (len(ytr), len(yva), len(yte)) == (1956, 416, 427), 'split sizes must match the paper'

    print('extracting features')
    Xtr, Xva, Xte = (extract(p, a.jobs) for p in (tr_p, va_p, te_p))

    out = {'_meta': {
        'n_train': len(ytr), 'n_val': len(yva), 'n_test': len(yte),
        'classes': CLASSES, 'feature_dim': int(Xtr.shape[1]), 'seeds': SEEDS,
        'trials_per_model': 6,
        'note': ('Selection on validation macro-F1 only, six trials per model -- the same '
                 'tuning budget the deep models received in Stage T. Test never consulted. '
                 'LogisticRegression and SVC are deterministic given fixed data, so their '
                 'across-seed sd is 0 by construction rather than by stability.'),
    }, 'models': {}}

    for name, grid in grids().items():
        print(f'\n=== {name} ===', flush=True)
        trials = []
        for hp in grid:
            t0 = time.time()
            pv = fit_predict(name, hp, Xtr, ytr, Xva, seed=42)
            f1 = f1_score(yva, pv, average='macro')
            trials.append({'hp': hp, 'val_macro_f1': float(f1),
                           'val_accuracy': float(accuracy_score(yva, pv))})
            print(f'  {hp} -> val mF1 {f1:.4f}  ({time.time() - t0:.1f}s)', flush=True)

        best = max(trials, key=lambda t: t['val_macro_f1'])
        print(f'  selected {best["hp"]}  val mF1 {best["val_macro_f1"]:.4f}', flush=True)

        seed_runs = []
        for s in SEEDS:
            pt = fit_predict(name, best['hp'], Xtr, ytr, Xte, seed=s)
            seed_runs.append({
                'seed': s,
                'test_accuracy': float(accuracy_score(yte, pt)),
                'test_macro_f1': float(f1_score(yte, pt, average='macro')),
                'per_class_f1': {c: float(v) for c, v in
                                 zip(CLASSES, f1_score(yte, pt, average=None,
                                                       labels=range(len(CLASSES))))},
                'confusion_matrix': confusion_matrix(yte, pt,
                                                     labels=range(len(CLASSES))).tolist(),
            })
        acc = np.array([r['test_accuracy'] for r in seed_runs])
        mf1 = np.array([r['test_macro_f1'] for r in seed_runs])
        out['models'][name] = {
            'trials': trials, 'selected_hp': best['hp'],
            'val_macro_f1': best['val_macro_f1'],
            'val_spread': float(max(t['val_macro_f1'] for t in trials)
                                - min(t['val_macro_f1'] for t in trials)),
            'test_acc_mean': float(acc.mean()), 'test_acc_sd': float(acc.std(ddof=1)),
            'test_macro_f1_mean': float(mf1.mean()), 'test_macro_f1_sd': float(mf1.std(ddof=1)),
            'seed_runs': seed_runs,
        }
        print(f'  TEST mF1 {mf1.mean():.4f} +- {mf1.std(ddof=1):.4f}  '
              f'acc {acc.mean():.4f} +- {acc.std(ddof=1):.4f}', flush=True)
        print(classification_report(yte, np.array(
            fit_predict(name, best['hp'], Xtr, ytr, Xte, seed=42)),
            target_names=CLASSES, digits=3, zero_division=0))

    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f'\nwritten: {p}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
