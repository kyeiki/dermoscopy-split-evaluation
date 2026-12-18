# scripts/45_validation_strata.py
"""Validation scores of the split experiment by lesion multiplicity. No training is run.

The validation subsets of the two protocols contain different images, so the validation-side difference
of Table 6 mixes two things: the advantage of validation images whose lesion also has images in the
training subset, and the composition of the validation subset. This script separates the two. Every
validation image is put into a stratum by the number of images its lesion has in the non-test pool:

  multi   the lesion has two or more images. Under the image-level protocol these images nearly always
          also have images in the training subset ("twin"); under the lesion-aware protocol the whole
          lesion is held out.
  single  the lesion has one image, so no twin can exist under either protocol.

The image-level model is scored on the multi stratum with twins and the lesion-aware model on the multi
stratum without twins; the class mix is almost the same on both sides. The single stratum compares the
two trained models on lesions that neither of them has seen.

The image-level split is rebuilt with the rule of build_leaked_split() in scripts/33_leakage_v2.py and
is checked against the validation prediction files.

Confidence intervals: a cluster bootstrap over the lesions of each group (N_BOOT resamples, random seed
RNG_SEED) gives the interval of the seed-averaged difference of each breakdown, conditional on the
trained models, as for the test-set differences of the manuscript. The lesions of the lesion-aware
validation subset are resampled once per resample and shared by the three seeds, because that subset is
one fixed draw; the image-level validation images are resampled separately for each seed. A resample in
which one of the seven classes has no image on one side has no balanced accuracy and is left out of that
interval (the number of resamples used is reported).

Usage (from the project root):  python scripts/45_validation_strata.py
Writes results/rev/validation_strata.csv and results/rev/validation_strata_bootstrap.json.
Exit status 1 when an assertion fails.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / 'data' / 'processed'
PRED = ROOT / 'results' / 'leak_v2' / 'preds'
OUT = ROOT / 'results' / 'rev' / 'validation_strata.csv'
OUT_BOOT = ROOT / 'results' / 'rev' / 'validation_strata_bootstrap.json'
N_BOOT = 2000
RNG_SEED = 2026
CONFIGS = ['edge', 'mnv3_scratch', 'resnet_scratch', 'effnet_scratch', 'mnv3_tl', 'resnet_tl', 'effnet_tl']
SEEDS = (42, 123, 2024)
VAL_FRAC = 0.1111                      # scripts/33_leakage_v2.py
CLASSES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
METRICS = ('accuracy', 'balanced_accuracy')
BREAKDOWNS = {'multi': ('twin', 'multi'), 'single': ('single', 'single')}     # left group, right group


def leaked_split(pool, seed):
    """the allocation of build_leaked_split(seed) in scripts/33_leakage_v2.py, without writing files"""
    rng = np.random.RandomState(seed)
    tr_parts, va_parts = [], []
    for _, g in pool.groupby('label', sort=True):
        idx = rng.permutation(len(g))
        n_val = max(1, int(round(VAL_FRAC * len(g))))
        va_parts.append(g.iloc[idx[:n_val]])
        tr_parts.append(g.iloc[idx[n_val:]])
    return pd.concat(tr_parts), pd.concat(va_parts)


def scores(df):
    y, yp = df.y_true.to_numpy(int), df.y_pred.to_numpy(int)
    # balanced accuracy is left empty when a class has no image in the stratum (only the small multi_held stratum)
    bal = 100 * balanced_accuracy_score(y, yp) if len(np.unique(y)) == len(CLASSES) else float('nan')
    return 100 * (yp == y).mean(), bal


def by_lesion(pred, part):
    """classes and correctness of the images of one stratum, sorted by lesion, and the image index of every lesion"""
    img = part.image.to_numpy()
    y = pred.loc[img, 'y_true'].to_numpy(int)
    correct = (pred.loc[img, 'y_pred'].to_numpy(int) == y).astype(float)
    les = part.set_index('image').loc[img, 'lesion_id'].to_numpy()
    order = np.argsort(les, kind='stable')
    y, correct, les = y[order], correct[order], les[order]
    start = list(np.unique(les, return_index=True)[1]) + [len(les)]
    return y, correct, [np.arange(start[i], start[i + 1]) for i in range(len(start) - 1)]


def resample(members, rng):
    """images of a bootstrap resample of the lesions"""
    return np.concatenate([members[j] for j in rng.randint(0, len(members), len(members))])


def boot_scores(y, correct, idx):
    """accuracy and balanced accuracy (percent) on the images idx; balanced accuracy is nan when a class is absent"""
    yy, cc = y[idx], correct[idx]
    cnt = np.bincount(yy, minlength=len(CLASSES))
    hits = np.bincount(yy, weights=cc, minlength=len(CLASSES))
    return 100 * cc.mean(), 100 * (hits / cnt).mean() if (cnt > 0).all() else float('nan')


def bootstrap(left, right, d, left_name, right_name):
    """interval of the seed-averaged difference, left group minus right group, for every configuration.

    left[config][seed] and right[config][seed] hold (y, correct, members) of one trained model on one group
    of validation images. right is the lesion-aware validation subset, one fixed draw that all seeds share.
    """
    rng = np.random.RandomState(RNG_SEED)
    reps = {c: {m: [] for m in METRICS} for c in CONFIGS}
    for _ in range(N_BOOT):
        ir = resample(right[CONFIGS[0]][SEEDS[0]][2], rng)
        il = {s: resample(left[CONFIGS[0]][s][2], rng) for s in SEEDS}
        for c in CONFIGS:
            diff = {m: [] for m in METRICS}
            for s in SEEDS:
                (al, bl), (ar, br) = boot_scores(*left[c][s][:2], il[s]), boot_scores(*right[c][s][:2], ir)
                diff['accuracy'].append(al - ar)
                diff['balanced_accuracy'].append(bl - br)          # nan when a class is absent for this seed
            for m in METRICS:
                reps[c][m].append(np.mean(diff[m]))
    out = {}
    for c in CONFIGS:
        out[c] = {}
        for m in METRICS:
            g = d[d.config == c].set_index(['protocol', 'stratum', 'seed'])[m]
            diff = np.array(reps[c][m])
            ok = diff[~np.isnan(diff)]
            per_run = {str(s): float(g['image-level', left_name, s] - g['lesion-aware', right_name, s]) for s in SEEDS}
            out[c][m] = dict(diff=float(np.mean(list(per_run.values()))), lo=float(np.percentile(ok, 2.5)),
                             hi=float(np.percentile(ok, 97.5)), n_boot=int(len(diff)), n_valid=int(len(ok)),
                             n_positive=int((diff > 0).sum()), per_run=per_run)
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    clean = {s: pd.read_csv(CLEAN / f'labels_{s}.csv') for s in ('train', 'val')}
    pool = pd.concat([clean['train'], clean['val']], ignore_index=True)
    mult = pool.groupby('lesion_id').image.count()
    n_multi = int((mult >= 2).sum())
    n_multi_img = int(mult[mult >= 2].sum())
    print(f'non-test pool: {len(pool)} images, {len(mult)} lesions; {n_multi} lesions ({100 * n_multi / len(mult):.1f} percent) '
          f'have two or more images and hold {n_multi_img} images ({100 * n_multi_img / len(pool):.1f} percent)')

    to_int = {k: i for i, k in enumerate(CLASSES)}
    cval = clean['val'].copy()
    cval['mult'] = cval.lesion_id.map(mult)
    c_multi, c_single = cval[cval.mult >= 2], cval[cval.mult == 1]
    print(f'lesion-aware validation: {len(cval)} images; multi {len(c_multi)} ({100 * len(c_multi) / len(cval):.1f} percent), '
          f'single {len(c_single)}')

    rows, groups = [], {}
    for s in SEEDS:
        tr, va = leaked_split(pool, s)
        tr_lesions = set(tr.lesion_id)
        va = va.assign(mult=va.lesion_id.map(mult), twin=va.lesion_id.isin(tr_lesions))
        groups[s] = {'twin': va[va.twin], 'multi_held': va[(va.mult >= 2) & ~va.twin], 'single': va[va.mult == 1]}
        assert sum(len(x) for x in groups[s].values()) == len(va) == 1001
        assert not (va[va.mult == 1].twin).any()
        nv_twin = 100 * (groups[s]['twin'].label == 'NV').mean()
        print(f'seed {s}: image-level validation {len(va)} images; ' + ', '.join(f'{k} {len(x)}' for k, x in groups[s].items())
              + f'; NV share of the twin stratum {nv_twin:.1f} percent')

    # stratum scores of every run
    side = {c: {'twin': {}, 'single': {}, 'multi': {}, 'single_clean': {}} for c in CONFIGS}
    for c in CONFIGS:
        for s in SEEDS:
            lv = pd.read_csv(PRED / f'{c}_s{s}_leaked_val.csv').set_index('image')
            cv = pd.read_csv(PRED / f'{c}_s{s}_clean_val.csv').set_index('image')
            va = pd.concat(list(groups[s].values()))
            assert set(lv.index) == set(va.image), (c, s, 'validation images of the image-level run differ from the rebuilt split')
            assert set(cv.index) == set(cval.image), (c, s, 'validation images of the lesion-aware run differ from labels_val.csv')
            assert (lv.loc[va.image, 'y_true'].to_numpy() == va.label.map(to_int).to_numpy()).all(), (c, s, 'class order')
            assert (cv.loc[cval.image, 'y_true'].to_numpy() == cval.label.map(to_int).to_numpy()).all(), (c, s, 'class order')
            for name, part in groups[s].items():
                a, b = scores(lv.loc[part.image])
                rows.append(dict(seed=s, config=c, protocol='image-level', stratum=name, n_images=len(part), accuracy=a, balanced_accuracy=b))
            for name, part in (('multi', c_multi), ('single', c_single)):
                a, b = scores(cv.loc[part.image])
                rows.append(dict(seed=s, config=c, protocol='lesion-aware', stratum=name, n_images=len(part), accuracy=a, balanced_accuracy=b))
            side[c]['twin'][s] = by_lesion(lv, groups[s]['twin'])
            side[c]['single'][s] = by_lesion(lv, groups[s]['single'])
            side[c]['multi'][s] = by_lesion(cv, c_multi)
            side[c]['single_clean'][s] = by_lesion(cv, c_single)
    d = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)

    m = d.groupby(['config', 'protocol', 'stratum'])[['accuracy', 'balanced_accuracy']].mean()
    for metric in METRICS:
        print(f'\n== validation {metric.replace("_", " ")} (percent), mean over three seeds')
        print(f"{'configuration':15s} {'twin':>7s} {'held':>7s} {'twin-held':>10s} | {'single L':>9s} {'single A':>9s} {'diff':>7s}")
        for c in CONFIGS:
            g = m.loc[c]
            print(f"{c:15s} {g[metric]['image-level', 'twin']:7.2f} {g[metric]['lesion-aware', 'multi']:7.2f} "
                  f"{g[metric]['image-level', 'twin'] - g[metric]['lesion-aware', 'multi']:+10.2f} | "
                  f"{g[metric]['image-level', 'single']:9.2f} {g[metric]['lesion-aware', 'single']:9.2f} "
                  f"{g[metric]['image-level', 'single'] - g[metric]['lesion-aware', 'single']:+7.2f}")
        twin = d[(d.protocol == 'image-level') & (d.stratum == 'twin')].set_index(['config', 'seed'])[metric]
        held = d[(d.protocol == 'lesion-aware') & (d.stratum == 'multi')].set_index(['config', 'seed'])[metric]
        sl = d[(d.protocol == 'image-level') & (d.stratum == 'single')].set_index(['config', 'seed'])[metric]
        sa = d[(d.protocol == 'lesion-aware') & (d.stratum == 'single')].set_index(['config', 'seed'])[metric]
        a, b = (twin - held).dropna(), (sl - sa).dropna()
        print(f'   per run, twin minus held-out multi ({len(a)} runs): min {a.min():+.2f}, median {a.median():+.2f}, max {a.max():+.2f}; '
              f'positive in {(a > 0).sum()} of {len(a)}')
        print(f'   per run, single minus single ({len(b)} runs): min {b.min():+.2f}, median {b.median():+.2f}, max {b.max():+.2f}; '
              f'positive in {(b > 0).sum()} of {len(b)}')

    # confidence intervals of the seed-averaged differences
    boot = {}
    for name, (ln, rn) in BREAKDOWNS.items():
        right = {c: side[c]['multi' if name == 'multi' else 'single_clean'] for c in CONFIGS}
        boot[name] = bootstrap({c: side[c][ln] for c in CONFIGS}, right, d, ln, rn)
    nv = lambda part: float(100 * (part.label == 'NV').mean())
    boot.update(n_boot=N_BOOT, seed=RNG_SEED, classes=CLASSES, seeds=list(SEEDS),
                pool=dict(images=int(len(pool)), lesions=int(len(mult)), multi_lesions=n_multi, multi_images=n_multi_img),
                groups={str(s): dict(twin=len(groups[s]['twin']), multi_held=len(groups[s]['multi_held']),
                                     single=len(groups[s]['single']), nv_share_twin=nv(groups[s]['twin'])) for s in SEEDS},
                lesion_aware=dict(multi=len(c_multi), single=len(c_single), nv_share_multi=nv(c_multi), nv_share_single=nv(c_single)))
    OUT_BOOT.write_text(json.dumps(boot, indent=1), encoding='utf-8')
    for name in BREAKDOWNS:
        for metric in METRICS:
            print(f'\n== {name}: seed-averaged difference ({metric.replace("_", " ")}), lesion-level bootstrap of {N_BOOT} resamples')
            for c in CONFIGS:
                x = boot[name][c][metric]
                print(f"   {c:15s} {x['diff']:+7.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]  resamples used {x['n_valid']}, positive in {x['n_positive']} of {x['n_boot']}")
    print(f'\nwritten: {OUT.relative_to(ROOT)} ({len(d)} rows), {OUT_BOOT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
