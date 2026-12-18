# scripts/34_revision_stats.py
"""Statistics for the revision experiment.

Reads the run records and per-image predictions written by scripts/33_leakage_v2.py
and produces the manuscript tables:

  tables/split_composition.*   composition and overlap of every split
  tables/benchmark_clean.*     clean-arm performance, mean +- SD over seeds
  tables/leakage.*             validation-side inflation and trained-model effect,
                               with lesion-level (cluster) bootstrap CIs and a
                               cluster sign-flip test, plus image-level McNemar
  tables/perclass_edge.*       per-class precision, recall, F1 of the testbed
  revision_stats_v2.json       all of the above in machine-readable form
  artifact_manifest_v2.csv     metric -> value -> source run

Inference notes
  * Images of the same lesion are not independent. Bootstrap resamples whole
    lesions; the paired test flips the clean/leaked label within whole lesions.
  * The seed-averaged difference is the quantity inferred: each bootstrap
    replicate recomputes every seed's difference on the resampled lesions and
    averages over seeds.

Usage (from the project root)
  python scripts/34_revision_stats.py [--results results/leak_v2] [--boot 2000] [--skip-inference]
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
ORDER = ['edge', 'mnv3_scratch', 'resnet_scratch', 'effnet_scratch',
         'mnv3_tl', 'resnet_tl', 'effnet_tl']
LABELS = {'edge': 'Edge-VMamba (DAP off)', 'mnv3_scratch': 'MobileNetV3-S scratch',
          'resnet_scratch': 'ResNet18 scratch', 'effnet_scratch': 'EfficientNet-B0 scratch',
          'mnv3_tl': 'MobileNetV3-S ImageNet', 'resnet_tl': 'ResNet18 ImageNet',
          'effnet_tl': 'EfficientNet-B0 ImageNet'}
K = len(CLASSES)


# ---------------------------------------------------------------- metrics
def fast_auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def macro_auc(y, probs):
    return float(np.nanmean([fast_auc(probs[y == c, c], probs[y != c, c]) for c in range(K)]))


def balanced_acc(y, pred):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    rows = cm.sum(1)
    if (rows == 0).any():
        return np.nan
    return float((np.diag(cm) / rows).mean())


def macro_f1(y, pred):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    rows, cols = cm.sum(1), cm.sum(0)
    f1 = np.where(rows + cols > 0, 2 * tp / np.maximum(rows + cols, 1), 0.0)
    return float(f1.mean())


def mcnemar_exact(correct_a, correct_b):
    n01 = int((correct_a & ~correct_b).sum())
    n10 = int((~correct_a & correct_b).sum())
    n = n01 + n10
    return {'n01': n01, 'n10': n10, 'p': (float(binomtest(min(n01, n10), n, 0.5).pvalue) if n else 1.0)}


def ci(d, lo=2.5, hi=97.5):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    return [float(np.percentile(d, lo)), float(np.percentile(d, hi))] if len(d) else [np.nan, np.nan]


def pm(vals, d=2):
    a = np.asarray(vals, float)
    if a.size == 0:
        return '-'
    if a.size == 1:
        return f'{a[0]:.{d}f}'
    return f'{a.mean():.{d}f} +- {a.std(ddof=1):.{d}f}'


# ---------------------------------------------------------------- inputs
def load_runs(res, include_smoke=False):
    out = {}
    for p in sorted((res / 'runs').glob('*.json')):
        r = json.load(open(p, encoding='utf-8'))
        if include_smoke or not r.get('smoke'):
            out[r['key']] = r
    return out


def load_preds(res, key, images):
    df = pd.read_csv(res / 'preds' / f'{key}_test.csv').set_index('image')
    df = df.loc[images]
    return df


def pairs(runs):
    out = {}
    for k, r in runs.items():
        other = f"{r['config']}_s{r['seed']}_{'leaked' if r['arm'] == 'clean' else 'clean'}"
        if other in runs:
            a, b = (r, runs[other]) if r['arm'] == 'clean' else (runs[other], r)
            out[(r['config'], r['seed'])] = (a, b)
    return out


class Lesions:
    def __init__(self, labels_test):
        self.images = labels_test.image.tolist()
        self.codes, uniq = pd.factorize(labels_test.lesion_id)
        self.n_groups = len(uniq)
        self.members = [np.flatnonzero(self.codes == g) for g in range(self.n_groups)]
        self.sizes = np.array([len(m) for m in self.members])
        self.multi = int((self.sizes >= 2).sum())


def cluster_inference(pc, pl, y, L, rng, n_boot, n_flip=50000):
    """pc, pl: lists over seeds of dict(pred=..., probs=..., correct=...)."""
    boot = [np.concatenate([L.members[g] for g in rng.randint(0, L.n_groups, L.n_groups)])
            for _ in range(n_boot)]
    S = len(pc)
    out = {}
    for name in ('acc', 'bal', 'auc'):
        d = []
        for idx in boot:
            per_seed = []
            for s in range(S):
                if name == 'acc':
                    va, vb = 100 * pl[s]['correct'][idx].mean(), 100 * pc[s]['correct'][idx].mean()
                elif name == 'bal':
                    va = 100 * balanced_acc(y[idx], pl[s]['pred'][idx])
                    vb = 100 * balanced_acc(y[idx], pc[s]['pred'][idx])
                else:
                    va, vb = macro_auc(y[idx], pl[s]['probs'][idx]), macro_auc(y[idx], pc[s]['probs'][idx])
                per_seed.append(va - vb)
            d.append(np.mean(per_seed))
        out[name] = ci(d)
    # cluster sign-flip on the seed-averaged correctness difference. The per-lesion sums are kept as
    # integers: the statistic is discrete, so many permutations tie with the observed one, and whether a
    # tie counts as ">= abs(T)" must not depend on floating-point summation order (it differed between
    # the campus PC and the laptop on 17 Dec 2026).
    dg = np.array([sum(int(pl[s]['correct'][m].sum()) - int(pc[s]['correct'][m].sum()) for s in range(S))
                   for m in L.members], dtype=np.int64)
    T = int(dg.sum())
    hits, done = 0, 0
    while done < n_flip:
        m = min(5000, n_flip - done)
        signs = rng.choice([-1, 1], size=(m, L.n_groups)).astype(np.int64)
        hits += int((np.abs(signs @ dg) >= abs(T)).sum())
        done += m
    out['signflip_p'] = hits / n_flip
    out['signflip_T'] = T / S
    return out


def legacy_audit():
    """Overlap in the leaked split of the original submission, if it is still on disk."""
    d = ROOT / 'data' / 'processed_leakage'
    if not all((d / f'labels_{s}.csv').exists() for s in ('train', 'val', 'test')):
        return None
    te = pd.read_csv(ROOT / 'data' / 'processed' / 'labels_test.csv')
    tr, va = pd.read_csv(d / 'labels_train.csv'), pd.read_csv(d / 'labels_val.csv')
    n_img = len(set(te.image) & set(tr.image))
    n_val = int(va.lesion_id.isin(set(tr.lesion_id)).sum())
    return {'source': str(d.relative_to(ROOT)),
            'clean_test_images_in_leaked_train': n_img,
            'clean_test_images_in_leaked_train_pct': round(100 * n_img / len(te), 2),
            'clean_test_images_whose_lesion_in_leaked_train': int(te.lesion_id.isin(set(tr.lesion_id)).sum()),
            'shared_lesions_train_val': len(set(tr.lesion_id) & set(va.lesion_id)),
            'val_images_with_lesion_in_train': n_val,
            'val_images_with_lesion_in_train_pct': round(100 * n_val / len(va), 2)}


def md_table(header, rows):
    line = '| ' + ' | '.join(str(h) for h in header) + ' |'
    sep = '|' + '|'.join('---' for _ in header) + '|'
    return '\n'.join([line, sep] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=str(ROOT / 'results' / 'leak_v2'))
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--rng-seed', type=int, default=2026)
    ap.add_argument('--skip-inference', action='store_true', help='point estimates only')
    ap.add_argument('--include-smoke', action='store_true', help='also use runs made with --smoke (testing only)')
    args = ap.parse_args()
    res = Path(args.results).resolve()
    try:
        shown = res.relative_to(ROOT)
    except ValueError:
        shown = res
    tab = res / 'tables'
    tab.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.rng_seed)

    labels_test = pd.read_csv(ROOT / 'data' / 'processed' / 'labels_test.csv')
    runs = load_runs(res, args.include_smoke)
    # keep the test images covered by every prediction file (all 1,004 for real runs; a subset for --smoke)
    avail = None
    for k in runs:
        f = res / 'preds' / f'{k}_test.csv'
        if not f.exists():
            raise SystemExit(f'missing prediction file: {f}')
        s = set(pd.read_csv(f, usecols=['image']).image)
        avail = s if avail is None else (avail & s)
    if avail is not None and len(avail) < len(labels_test):
        print(f'note: predictions cover {len(avail)} of {len(labels_test)} test images; using the covered ones')
        labels_test = labels_test[labels_test.image.isin(avail)].reset_index(drop=True)
    L = Lesions(labels_test)
    y = np.array([CLASSES.index(c) for c in labels_test.label])
    pr = pairs(runs)
    print(f'runs found: {len(runs)} | complete clean/leaked pairs: {len(pr)} | '
          f'test images {len(y)} in {L.n_groups} lesions ({L.multi} with >=2 images)')

    everything = {'created': datetime.now().isoformat(timespec='seconds'), 'n_test': int(len(y)),
                  'n_lesions': int(L.n_groups), 'n_lesions_multi_image': L.multi,
                  'n_bootstrap': (0 if args.skip_inference else args.boot), 'rng_seed': args.rng_seed}

    # ---- split composition
    aud = json.load(open(res / 'split_audit.json', encoding='utf-8')) if (res / 'split_audit.json').exists() else None
    if aud:
        rows = []
        for a in aud['arms']:
            seen_n, seen_p = a['val_images_with_lesion_in_train'], a['val_images_with_lesion_in_train_pct']
            rows.append([a['arm'], a['seed'] if a['seed'] is not None else 'fixed', a['train']['images'],
                         a['train']['lesions'], a['val']['images'], a['val']['lesions'],
                         f'{seen_n} ({seen_p:.1f}%)', a['test_images_in_train_or_val']])
        text = md_table(['Arm', 'Seed', 'Train images', 'Train lesions', 'Val images', 'Val lesions',
                         'Val images with lesion in train', 'Test images in train/val'], rows)
        (tab / 'split_composition.md').write_text(text + '\n', encoding='utf-8')
        pd.DataFrame(rows, columns=['arm', 'seed', 'train_images', 'train_lesions', 'val_images', 'val_lesions',
                                    'val_images_with_lesion_in_train', 'test_images_in_train_or_val']
                     ).to_csv(tab / 'split_composition.csv', index=False)
        everything['split_audit'] = aud
    legacy = legacy_audit()
    everything['legacy_split_audit'] = legacy
    if legacy:
        (res / 'legacy_split_audit.json').write_text(json.dumps(legacy, indent=2), encoding='utf-8')

    # ---- clean-arm benchmark and per-class table for the testbed
    bench = []
    for c in ORDER:
        recs = sorted([r for r in runs.values() if r['config'] == c and r['arm'] == 'clean'], key=lambda r: r['seed'])
        if not recs:
            continue
        g = lambda k: [100 * r['test'][k] for r in recs]  # noqa: E731
        bench.append({'config': c, 'label': LABELS[c], 'n_seeds': len(recs), 'seeds': [r['seed'] for r in recs],
                      'accuracy_mean': float(np.mean(g('accuracy'))), 'accuracy_sd': float(np.std(g('accuracy'), ddof=1)) if len(recs) > 1 else None,
                      'balanced_accuracy_mean': float(np.mean(g('balanced_accuracy'))),
                      'balanced_accuracy_sd': float(np.std(g('balanced_accuracy'), ddof=1)) if len(recs) > 1 else None,
                      'macro_auc_mean': float(np.mean([r['test']['macro_auc'] for r in recs])),
                      'macro_auc_sd': float(np.std([r['test']['macro_auc'] for r in recs], ddof=1)) if len(recs) > 1 else None,
                      'macro_f1_mean': float(np.mean(g('macro_f1'))),
                      'macro_f1_sd': float(np.std(g('macro_f1'), ddof=1)) if len(recs) > 1 else None,
                      'epochs_mean': float(np.mean([r['epochs_run'] for r in recs])),
                      'epochs_sd': float(np.std([r['epochs_run'] for r in recs], ddof=1)) if len(recs) > 1 else None,
                      'params_M': recs[0]['params_M'],
                      'alloc_peak_gb_max': float(max(r['alloc_peak_gb'] for r in recs)),
                      'per_seed': {str(r['seed']): {k: r['test'][k] for k in ('accuracy', 'balanced_accuracy', 'macro_auc', 'macro_f1')} for r in recs}})
    def sdm(m, s):
        return f'{m:.2f}' if s is None else f'{m:.2f} +- {s:.2f}'

    def sdm4(m, s):
        return f'{m:.4f}' if s is None else f'{m:.4f} +- {s:.4f}'
    text = md_table(['Configuration', 'Seeds (n)', 'Accuracy (%)', 'Balanced acc. (%)', 'Macro-AUC', 'Macro-F1', 'Params (M)'],
                    [[b['label'], f"{','.join(map(str, b['seeds']))} ({b['n_seeds']})",
                      sdm(b['accuracy_mean'], b['accuracy_sd']), sdm(b['balanced_accuracy_mean'], b['balanced_accuracy_sd']),
                      sdm4(b['macro_auc_mean'], b['macro_auc_sd']), sdm(b['macro_f1_mean'], b['macro_f1_sd']), f"{b['params_M']:.2f}"] for b in bench])
    (tab / 'benchmark_clean.md').write_text(text + '\n', encoding='utf-8')
    pd.DataFrame([{k: v for k, v in b.items() if k != 'per_seed'} for b in bench]).to_csv(tab / 'benchmark_clean.csv', index=False)
    everything['benchmark_clean'] = bench

    perclass = {}
    for c in ORDER:
        recs = sorted([r for r in runs.values() if r['config'] == c and r['arm'] == 'clean'], key=lambda r: r['seed'])
        if not recs:
            continue
        rows = []
        for cls in CLASSES:
            vals = {m: [r['test']['per_class'][cls][m] for r in recs] for m in ('precision', 'recall', 'f1', 'specificity', 'roc_auc', 'pr_auc')}
            rows.append({'class': cls, **{f'{m}_mean': float(np.mean(v)) for m, v in vals.items()},
                         **{f'{m}_sd': (float(np.std(v, ddof=1)) if len(v) > 1 else None) for m, v in vals.items()},
                         'support': recs[0]['test']['per_class'][cls]['support']})
        perclass[c] = rows
    if 'edge' in perclass:
        def c3(r, m):
            s = r[m + '_sd']
            return f"{r[m + '_mean']:.3f}" if s is None else f"{r[m + '_mean']:.3f} +- {s:.3f}"

        text = md_table(['Class', 'Precision', 'Recall', 'F1', 'Specificity', 'ROC-AUC', 'PR-AUC', 'Support'],
                        [[r['class']] + [c3(r, m) for m in ('precision', 'recall', 'f1', 'specificity', 'roc_auc', 'pr_auc')]
                         + [r['support']] for r in perclass['edge']])
        (tab / 'perclass_edge.md').write_text(text + '\n', encoding='utf-8')
        pd.DataFrame(perclass['edge']).to_csv(tab / 'perclass_edge.csv', index=False)
    everything['perclass_clean'] = perclass

    # ---- leakage: validation-side inflation and trained-model effect
    leak = []
    for c in ORDER:
        seeds = sorted(s for (cc, s) in pr if cc == c)
        if not seeds:
            continue
        pc, pl = [], []
        row = {'config': c, 'label': LABELS[c], 'seeds': seeds, 'per_seed': {}}
        for s in seeds:
            a, b = pr[(c, s)]
            da, db = load_preds(res, a['key'], L.images), load_preds(res, b['key'], L.images)
            ya = da.y_true.values.astype(int)
            assert (ya == y).all() and (db.y_true.values.astype(int) == y).all()
            pa, pb = da.y_pred.values.astype(int), db.y_pred.values.astype(int)
            qa, qb = da[[f'p_{k}' for k in CLASSES]].values, db[[f'p_{k}' for k in CLASSES]].values
            pc.append({'pred': pa, 'probs': qa, 'correct': pa == y})
            pl.append({'pred': pb, 'probs': qb, 'correct': pb == y})
            # validation-side inflation (each model on its own validation set)
            v = {m: 100 * (b['val'][m] - a['val'][m]) for m in ('accuracy', 'balanced_accuracy')}
            t = {m: (100 * (b['test'][m] - a['test'][m]) if m != 'macro_auc' else (b['test'][m] - a['test'][m]))
                 for m in ('accuracy', 'balanced_accuracy', 'macro_auc')}
            row['per_seed'][str(s)] = {
                'val_acc_clean': 100 * a['val']['accuracy'], 'val_acc_leaked': 100 * b['val']['accuracy'], 'd_val_acc': v['accuracy'],
                'val_bal_clean': 100 * a['val']['balanced_accuracy'], 'val_bal_leaked': 100 * b['val']['balanced_accuracy'],
                'd_val_bal': v['balanced_accuracy'],
                'test_acc_clean': 100 * a['test']['accuracy'], 'test_acc_leaked': 100 * b['test']['accuracy'], 'd_test_acc': t['accuracy'],
                'test_bal_clean': 100 * a['test']['balanced_accuracy'], 'test_bal_leaked': 100 * b['test']['balanced_accuracy'],
                'd_test_bal': t['balanced_accuracy'],
                'test_auc_clean': a['test']['macro_auc'], 'test_auc_leaked': b['test']['macro_auc'], 'd_test_auc': t['macro_auc'],
                'mcnemar_image_level': mcnemar_exact(pa == y, pb == y),
                'epochs_clean': a['epochs_run'], 'epochs_leaked': b['epochs_run']}
        agg = {}
        for m in ('d_val_acc', 'd_val_bal', 'd_test_acc', 'd_test_bal', 'd_test_auc'):
            v = np.array([row['per_seed'][str(s)][m] for s in seeds])
            agg[m] = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)) if len(v) > 1 else None, 'values': v.tolist()}
        row.update(agg)
        if not args.skip_inference:
            row['lesion_level'] = cluster_inference(pc, pl, y, L, rng, args.boot)
            print(f"[inference] {c}: d_test_acc mean {agg['d_test_acc']['mean']:+.2f} pp, "
                  f"CI {row['lesion_level']['acc']}, sign-flip p = {row['lesion_level']['signflip_p']:.4f}")
        leak.append(row)
    rows = []
    for r in leak:
        ll = r.get('lesion_level', {})
        ps = r['per_seed']
        mcn = [ps[str(s)]['mcnemar_image_level']['p'] for s in r['seeds']]
        rows.append([r['label'], len(r['seeds']),
                     ', '.join(f"{ps[str(s)]['d_val_acc']:+.2f}" for s in r['seeds']), pm(r['d_val_acc']['values']),
                     ', '.join(f"{ps[str(s)]['d_val_bal']:+.2f}" for s in r['seeds']), pm(r['d_val_bal']['values']),
                     ', '.join(f"{ps[str(s)]['d_test_acc']:+.2f}" for s in r['seeds']), pm(r['d_test_acc']['values']),
                     (f"[{ll['acc'][0]:+.2f}, {ll['acc'][1]:+.2f}]" if ll else '-'),
                     (f"{ll['signflip_p']:.4f}" if ll else '-'),
                     ', '.join(f'{p:.3f}' for p in mcn),
                     pm(r['d_test_bal']['values']),
                     (f"{r['d_test_auc']['mean']:+.4f} [{ll['auc'][0]:+.4f}, {ll['auc'][1]:+.4f}]" if ll else f"{r['d_test_auc']['mean']:+.4f}")])
    text = md_table(['Configuration', 'Seeds (n)', 'Val acc. delta per seed (pp)', 'Mean +- SD',
                     'Val bal. acc. delta per seed (pp)', 'Mean +- SD',
                     'Test acc. delta per seed (pp)', 'Mean +- SD', '95% CI (lesion bootstrap, pp)',
                     'p (lesion sign-flip)', 'p (McNemar, per seed)', 'Test bal. acc. delta (pp)',
                     'Test macro-AUC delta [95% CI]'], rows)
    (tab / 'leakage.md').write_text(text + '\n', encoding='utf-8')
    flat = []
    for r in leak:
        for s in r['seeds']:
            p = r['per_seed'][str(s)]
            flat.append({'config': r['config'], 'seed': s, **{k: v for k, v in p.items() if k != 'mcnemar_image_level'},
                         'mcnemar_p': p['mcnemar_image_level']['p']})
    pd.DataFrame(flat).to_csv(tab / 'leakage_per_seed.csv', index=False)
    everything['leakage'] = leak

    # ---- machine-readable outputs and manifest
    with open(res / 'revision_stats_v2.json', 'w', encoding='utf-8') as f:
        json.dump(everything, f, indent=2)
    man = []
    for b in bench:
        for k in ('accuracy', 'balanced_accuracy', 'macro_auc'):
            man.append([f"{b['config']}.clean.{k}.mean", f"{b[k + '_mean']:.6f}", 'results/leak_v2/tables/benchmark_clean.csv'])
    for r in leak:
        for k in ('d_val_acc', 'd_val_bal', 'd_test_acc', 'd_test_bal', 'd_test_auc'):
            man.append([f"{r['config']}.{k}.mean", f"{r[k]['mean']:.6f}", 'results/leak_v2/tables/leakage_per_seed.csv'])
    pd.DataFrame(man, columns=['metric', 'value', 'source']).to_csv(res / 'artifact_manifest_v2.csv', index=False)

    print('\n' + text)
    print(f"\ntables written to {shown / 'tables'}")
    if legacy:
        print(f"legacy split (original submission): {legacy['clean_test_images_in_leaked_train_pct']}% of the clean test "
              f"images were inside its leaked training set")


if __name__ == '__main__':
    main()
