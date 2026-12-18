# scripts/35_figures.py
"""Figures of the revised manuscript.

Reads what the revision experiment left on disk:
  results/leak_v2/revision_stats_v2.json   written by scripts/34_revision_stats.py
  results/leak_v2/runs/<key>.json          written by scripts/33_leakage_v2.py
  results/leak_v2/preds/<key>_test.csv     per-image predictions on the locked test set
  logs/<run_name>/epoch_history.csv        training history of every run
and, for the exploratory pruning ablation kept from the first submission,
  results/revision_stats.json, results/bench_robust.json

Writes to results/rev/ (600 dpi, sized for the 15.5 cm text width of the MJI template):
  fig2_inflation.png         validation-side inflation and trained-model effect of every
                             configuration, with lesion-bootstrap confidence intervals
  fig3_benchmark.png         lesion-aware performance, mean +- SD over seeds
  fig4_confusion.png         row-normalized confusion matrix of the testbed, counts in brackets
  fig4_confusion_pair.png    the same under the lesion-aware and the image-level protocol
  fig5_dap.png               exploratory pruning ablation (single-seed runs, first submission)
  figS1_training_curves.png  validation balanced accuracy per epoch, lesion-aware versus image-level
  figx_split_overlap.png     share of validation images whose lesion also appears in training

--demo draws the same figures from invented data into results/rev_demo/, watermarked, so
that the layout can be checked before the real results exist. Nothing produced by --demo
may be used in the manuscript.

Usage (from the project root)
  python scripts/35_figures.py            real results
  python scripts/35_figures.py --demo     layout test with invented data
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results' / 'leak_v2'
CLASSES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
ORDER = ['edge', 'mnv3_scratch', 'resnet_scratch', 'effnet_scratch', 'mnv3_tl', 'resnet_tl', 'effnet_tl']
SHORT = {'edge': 'Edge-VMamba', 'mnv3_scratch': 'MobileNetV3-S', 'resnet_scratch': 'ResNet18',
         'effnet_scratch': 'EfficientNet-B0', 'mnv3_tl': 'MobileNetV3-S', 'resnet_tl': 'ResNet18',
         'effnet_tl': 'EfficientNet-B0'}
TIER = {'edge': 'no pruning', 'mnv3_scratch': 'scratch', 'resnet_scratch': 'scratch',
        'effnet_scratch': 'scratch', 'mnv3_tl': 'ImageNet', 'resnet_tl': 'ImageNet',
        'effnet_tl': 'ImageNet'}
DARK, MID, LIGHT, GRID = '#000000', '#6e6e6e', '#d9d9d9', '#e3e3e3'
DPI = 600
FIG_W = 15.5 / 2.54          # text width of the MJI template in inches; a figure is placed in the
                             # manuscript at exactly this width, so the font sizes below are final
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10, 'xtick.labelsize': 9,
    'ytick.labelsize': 9, 'legend.fontsize': 9, 'axes.unicode_minus': False,
    'axes.linewidth': 0.8, 'savefig.dpi': DPI, 'axes.spines.top': False, 'axes.spines.right': False,
})


# ---------------------------------------------------------------- inputs
def load_real():
    stats = json.load(open(RES / 'revision_stats_v2.json', encoding='utf-8'))
    runs = {}
    for p in sorted((RES / 'runs').glob('*.json')):
        r = json.load(open(p, encoding='utf-8'))
        if not r.get('smoke'):
            runs[r['key']] = r

    def preds(key):
        return pd.read_csv(RES / 'preds' / f'{key}_test.csv')

    def history(rec):
        return pd.read_csv(ROOT / 'logs' / rec['run_name'] / 'epoch_history.csv')
    return stats, runs, preds, history


def load_demo(rng):
    """Same shapes as the real inputs, invented numbers."""
    seeds = (42, 123, 2024)
    support = np.array([115, 670, 50, 36, 103, 16, 14])
    acc0 = {'edge': 63.0, 'mnv3_scratch': 67.0, 'resnet_scratch': 71.0, 'effnet_scratch': 65.0,
            'mnv3_tl': 77.0, 'resnet_tl': 81.0, 'effnet_tl': 77.0}
    val_infl = {'edge': 2.9, 'mnv3_scratch': 3.6, 'resnet_scratch': 2.4, 'effnet_scratch': 3.1,
                'mnv3_tl': 1.7, 'resnet_tl': 1.1, 'effnet_tl': 1.4}
    test_eff = {'edge': 1.1, 'mnv3_scratch': 1.5, 'resnet_scratch': 0.8, 'effnet_scratch': 1.2,
                'mnv3_tl': 0.5, 'resnet_tl': 0.3, 'effnet_tl': 0.4}
    recall = np.array([0.56, 0.72, 0.52, 0.53, 0.59, 0.12, 0.71])
    y = np.repeat(np.arange(len(CLASSES)), support)

    def draw(recall_):
        prob = np.tile(np.array([0.25, 0.05, 0.10, 0.10, 0.30, 0.05, 0.15]), (len(CLASSES), 1))
        np.fill_diagonal(prob, recall_)
        prob = prob / prob.sum(1, keepdims=True)
        return np.array([rng.choice(len(CLASSES), p=prob[c]) for c in y])

    def curves(n, plateau, noise):
        e = np.arange(1, n + 1)
        return plateau - 30 * np.exp(-0.25 * e) + rng.normal(0, noise, n)

    runs, preds_df, hist, leakage, bench, perclass = {}, {}, {}, [], [], {}
    for c in ORDER:
        per_seed, recs = {}, []
        for s in seeds:
            arm = {}
            for a in ('clean', 'leaked'):
                if a == 'clean':
                    t_acc, t_bal = acc0[c] + rng.normal(0, 1.0), acc0[c] - 12 + rng.normal(0, 1.0)
                    v_acc, v_bal = t_acc + rng.normal(0, 1.5), t_bal + rng.normal(0, 1.5)
                    n_ep = int(rng.randint(24, 50))
                else:
                    t_acc = arm['clean'][0] + test_eff[c] + rng.normal(0, 1.0)
                    t_bal = arm['clean'][1] + test_eff[c] + rng.normal(0, 1.0)
                    v_acc = arm['clean'][2] + val_infl[c] + rng.normal(0, 0.8)
                    v_bal = arm['clean'][3] + val_infl[c] + rng.normal(0, 0.8)
                    n_ep = int(rng.randint(24, 50))
                arm[a] = (t_acc, t_bal, v_acc, v_bal)
                key = f'{c}_s{s}_{a}'
                h = pd.DataFrame({'epoch': np.arange(n_ep), 'val_balanced_accuracy': curves(n_ep, v_bal, 0.9)})
                runs[key] = {'key': key, 'config': c, 'arm': a, 'seed': s, 'run_name': f'demo_{key}',
                             'best_epoch': int(np.argmax(h.val_balanced_accuracy.values))}
                preds_df[key] = pd.DataFrame({'y_true': y, 'y_pred': draw(recall + (0.02 if a == 'leaked' else 0))})
                hist[runs[key]['run_name']] = h
                recs.append({'config': c, 'arm': a, 'seed': s, 'test': {'accuracy': t_acc / 100, 'balanced_accuracy': t_bal / 100,
                                                                         'macro_auc': 0.80 + t_bal / 500, 'macro_f1': t_bal / 130},
                             'epochs_run': n_ep, 'params_M': 3.2 if c == 'edge' else 5.0})
            (tc, bc, vc, vbc), (tl, bl, vl, vbl) = arm['clean'], arm['leaked']
            per_seed[str(s)] = {'val_acc_clean': vc, 'val_acc_leaked': vl, 'd_val_acc': vl - vc, 'val_bal_clean': vbc,
                                'val_bal_leaked': vbl, 'd_val_bal': vbl - vbc, 'test_acc_clean': tc, 'test_acc_leaked': tl,
                                'd_test_acc': tl - tc, 'test_bal_clean': bc, 'test_bal_leaked': bl, 'd_test_bal': bl - bc,
                                'test_auc_clean': 0.80 + bc / 500, 'test_auc_leaked': 0.80 + bl / 500,
                                'd_test_auc': (bl - bc) / 500, 'epochs_clean': 0, 'epochs_leaked': 0}
        row = {'config': c, 'label': SHORT[c], 'seeds': list(seeds), 'per_seed': per_seed}
        for m in ('d_val_acc', 'd_val_bal', 'd_test_acc', 'd_test_bal', 'd_test_auc'):
            v = np.array([per_seed[str(s)][m] for s in seeds])
            row[m] = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)), 'values': v.tolist()}
        half = float(abs(rng.uniform(0.8, 1.6)))
        row['lesion_level'] = {'acc': [row['d_test_acc']['mean'] - half, row['d_test_acc']['mean'] + half],
                               'bal': [row['d_test_bal']['mean'] - half, row['d_test_bal']['mean'] + half],
                               'auc': [row['d_test_auc']['mean'] - 0.01, row['d_test_auc']['mean'] + 0.01],
                               'signflip_p': float(rng.uniform(0.001, 0.4))}
        leakage.append(row)
        clean = [r for r in recs if r['arm'] == 'clean']
        bench.append({'config': c, 'label': SHORT[c], 'seeds': list(seeds), 'n_seeds': len(seeds),
                      **{f'{m}_{q}': float(f([r['test'][m] for r in clean])) for m in ('accuracy', 'balanced_accuracy', 'macro_auc', 'macro_f1')
                         for q, f in (('mean', np.mean), ('sd', np.std))},
                      'epochs_mean': float(np.mean([r['epochs_run'] for r in clean])),
                      'epochs_sd': float(np.std([r['epochs_run'] for r in clean], ddof=1)),
                      'params_M': clean[0]['params_M'], 'alloc_peak_gb_max': 0.63 if c == 'edge' else 0.9,
                      'per_seed': {str(r['seed']): {k: r['test'][k] for k in ('accuracy', 'balanced_accuracy', 'macro_auc', 'macro_f1')}
                                   for r in clean}})
        perclass[c] = [{'class': k, 'support': int(support[i]),
                        **{f'{m}_{q}': float(f(np.array([0.5, 0.52, 0.55][:len(seeds)])))
                           for m in ('precision', 'recall', 'f1', 'specificity', 'roc_auc', 'pr_auc')
                           for q, f in (('mean', np.mean), ('sd', np.std))}} for i, k in enumerate(CLASSES)]
    audit = RES / 'split_audit.json'
    stats = {'benchmark_clean': bench, 'perclass_clean': perclass, 'leakage': leakage,
             'split_audit': json.load(open(audit, encoding='utf-8')) if audit.exists() else None}

    def preds(key):
        return preds_df[key]

    def history(rec):
        return hist[rec['run_name']]
    return stats, runs, preds, history


# ---------------------------------------------------------------- helpers
def watermark(fig):
    fig.text(0.5, 0.5, 'INVENTED DATA: LAYOUT TEST ONLY', ha='center', va='center', rotation=28,
             fontsize=24, color='red', alpha=0.30, zorder=1000)


def whisker(ax, lo, hi, y, width, cap):
    ax.plot([lo, hi], [y, y], color=DARK, linewidth=width, solid_capstyle='butt', zorder=2)
    for v in (lo, hi):
        ax.plot([v, v], [y - cap, y + cap], color=DARK, linewidth=0.9, zorder=2)


def bracket(ax, y0, y1, text):
    """Tier label drawn to the right of a group of rows (y0 above y1)."""
    tr = ax.get_yaxis_transform()
    ax.plot([1.015, 1.015], [y1 - 0.32, y0 + 0.32], color=MID, linewidth=0.7, transform=tr, clip_on=False)
    ax.text(1.035, (y0 + y1) / 2, text, rotation=270, va='center', ha='left', fontsize=8.5, color='#333333', transform=tr)


def row_layout(ax, y, cfgs, tier_labels=True):
    ax.set_yticks(y, [SHORT[c] for c in cfgs])
    ax.set_ylim(-0.6, len(cfgs) - 0.4)
    for i in range(len(cfgs) - 1):             # separators between groups, from the order of the rows
        if TIER[cfgs[i]] != TIER[cfgs[i + 1]]:
            ax.axhline((y[i] + y[i + 1]) / 2, color=MID, linewidth=0.6, linestyle=(0, (2, 2)))
    if tier_labels:
        bracket(ax, y[0], y[0], TIER[cfgs[0]])
        bracket(ax, y[1], y[3], TIER[cfgs[1]])
        bracket(ax, y[4], y[6], TIER[cfgs[4]])
    ax.grid(True, axis='x', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figures
def fig_inflation(stats, out, demo):
    leak = {r['config']: r for r in stats['leakage']}
    cfgs = [c for c in ORDER if c in leak]
    panels = [('d_val_acc', 'sd', '(a) Validation accuracy'), ('d_val_bal', 'sd', '(b) Validation balanced accuracy'),
              ('d_test_acc', 'ci', '(c) Test accuracy'), ('d_test_bal', 'ci', '(d) Test balanced accuracy')]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 5.0), sharey=True, sharex='row')
    y = np.arange(len(cfgs))[::-1]
    for k, (ax, (m, kind, title)) in enumerate(zip(axes.flat, panels)):
        for yi, c in zip(y, cfgs):
            r = leak[c]
            vals = np.array(r[m]['values'], float)
            spread = np.linspace(-0.17, 0.17, len(vals)) if len(vals) > 1 else np.zeros(1)
            ax.scatter(vals, yi + spread, s=15, facecolors='white', edgecolors=MID, linewidths=0.7, zorder=3)
            if kind == 'ci' and r.get('lesion_level'):
                lo, hi = r['lesion_level']['acc' if m == 'd_test_acc' else 'bal']
                whisker(ax, lo, hi, yi, width=1.6, cap=0.13)
            else:
                sd = r[m]['sd'] or 0.0
                whisker(ax, r[m]['mean'] - sd, r[m]['mean'] + sd, yi, width=0.8, cap=0.09)
            ax.scatter([r[m]['mean']], [yi], s=30, color=DARK, zorder=4)
        ax.axvline(0, color=DARK, linewidth=0.8)
        ax.set_title(title)
        if k >= 2:
            ax.set_xlabel('Image-level minus lesion-aware' + chr(10) + '(percentage points)', fontsize=9)
        row_layout(ax, y, cfgs)
    fig.text(0.012, 0.765, 'Validation-side inflation', rotation=90, va='center', ha='left', fontsize=10)
    fig.text(0.012, 0.29, 'Trained-model effect on the locked test set', rotation=90, va='center', ha='left', fontsize=10)
    handles = [Line2D([], [], marker='o', linestyle='none', markerfacecolor='white', markeredgecolor=MID, markersize=4.5, label='individual seed'),
               Line2D([], [], marker='o', linestyle='none', color=DARK, markersize=5, label='mean over seeds'),
               Line2D([], [], color=DARK, linewidth=1.6, label='95% confidence interval, lesion bootstrap'),
               Line2D([], [], color=DARK, linewidth=0.8, label='standard deviation over seeds')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.56, -0.005))
    fig.subplots_adjust(left=0.225, right=0.90, top=0.94, bottom=0.215, wspace=0.15, hspace=0.26)
    if demo:
        watermark(fig)
    fig.savefig(out / 'fig2_inflation.png')
    plt.close(fig)


def fig_benchmark(stats, out, demo):
    bench = [b for c in ORDER for b in stats['benchmark_clean'] if b['config'] == c]
    metrics = [('accuracy', 1.0, 'Accuracy (%)'), ('balanced_accuracy', 1.0, 'Balanced accuracy (%)'),   # *_mean already in percent
               ('macro_auc', 1.0, 'Macro-averaged AUC')]
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 3.0), sharey=True)
    y = np.arange(len(bench))[::-1]
    for i, (ax, (m, scale, lab)) in enumerate(zip(axes, metrics)):
        for yi, b in zip(y, bench):
            mean, sd = scale * b[f'{m}_mean'], scale * (b[f'{m}_sd'] or 0.0)
            ax.plot([mean - sd, mean + sd], [yi, yi], color=MID, linewidth=1.0, zorder=2)
            ax.scatter([mean], [yi], s=34, color=DARK, zorder=3)
        ax.set_xlabel(lab)
        ax.set_title(['(a)', '(b)', '(c)'][i], loc='left')
        row_layout(ax, y, [b['config'] for b in bench], tier_labels=(i == 2))
    fig.legend(handles=[Line2D([], [], marker='o', color=DARK, linestyle='none', markersize=5, label='mean over seeds'),
                        Line2D([], [], color=MID, linewidth=1.0, label='standard deviation over seeds')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.02))
    fig.subplots_adjust(left=0.235, right=0.895, top=0.94, bottom=0.26, wspace=0.10)
    if demo:
        watermark(fig)
    fig.savefig(out / 'fig3_benchmark.png')
    plt.close(fig)


def draw_confusion(ax, yt, yp, cell_font, tick_font):
    k = len(CLASSES)
    cm = np.zeros((k, k), int)
    np.add.at(cm, (np.asarray(yt, int), np.asarray(yp, int)), 1)
    norm = 100.0 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap='Greys', vmin=0, vmax=100, interpolation='nearest')
    ax.set_xticks(np.arange(k), CLASSES, rotation=45, ha='right', fontsize=tick_font)
    ax.set_yticks(np.arange(k), CLASSES, fontsize=tick_font)
    ax.set_xticks(np.arange(-0.5, k), minor=True)
    ax.set_yticks(np.arange(-0.5, k), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.2)
    ax.tick_params(which='minor', length=0)
    ax.tick_params(which='major', length=0)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f'{norm[i, j]:.0f}\n({cm[i, j]})', ha='center', va='center', fontsize=cell_font,
                    linespacing=1.0, color='white' if norm[i, j] > 55 else 'black')
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    for s in ax.spines.values():
        s.set_visible(False)
    return cm


def pick_seed(runs, config, seed):
    have = sorted(r['seed'] for k, r in runs.items() if r['config'] == config and not r.get('smoke')
                  and f'{config}_s{r["seed"]}_clean' in runs and f'{config}_s{r["seed"]}_leaked' in runs)
    if not have:
        return None
    return seed if seed in have else have[0]


def fig_confusion(runs, preds, seed, out, demo):
    config = 'edge'
    s = pick_seed(runs, config, seed)
    if s is None:
        print('  confusion matrix skipped: no complete pair for', config)
        return None
    for name, arms, size, cell_font in (('fig4_confusion.png', ['clean'], (4.0, 3.9), 8.0),
                                        ('fig4_confusion_pair.png', ['clean', 'leaked'], (6.3, 3.6), 7.2)):
        fig, axes = plt.subplots(1, len(arms), figsize=size, sharey=len(arms) > 1)
        axes = np.atleast_1d(axes)
        for i, (ax, arm) in enumerate(zip(axes, arms)):
            df = preds(f'{config}_s{s}_{arm}')
            draw_confusion(ax, df.y_true.values, df.y_pred.values, cell_font, 9.0)
            if i > 0:
                ax.tick_params(labelleft=False)
                ax.set_ylabel('')
            if len(arms) > 1:
                ax.set_title({'clean': 'Lesion-aware protocol', 'leaked': 'Image-level protocol'}[arm])
        if len(arms) == 1:
            fig.subplots_adjust(left=0.18, right=0.98, top=0.98, bottom=0.25)
        else:
            fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.25, wspace=0.12)
        if demo:
            watermark(fig)
        fig.savefig(out / name)
        plt.close(fig)
    return s


def fig_curves(runs, history, seed, out, demo):
    fig, axes = plt.subplots(2, 4, figsize=(FIG_W, 3.9))
    made = False
    for k, (ax, c) in enumerate(zip(axes.flat, ORDER)):
        for arm, style in (('clean', dict(color=DARK, linestyle='-')), ('leaked', dict(color=MID, linestyle='--'))):
            rec = runs.get(f'{c}_s{seed}_{arm}')
            if rec is None:
                continue
            h = history(rec).dropna(subset=['val_balanced_accuracy'])
            ax.plot(h.epoch + 1, h.val_balanced_accuracy, linewidth=1.1, **style)
            best = h.loc[h.epoch == rec['best_epoch'], 'val_balanced_accuracy']
            if len(best):
                ax.scatter([rec['best_epoch'] + 1], best, s=14, color=DARK, zorder=3)
            made = True
        ax.set_title(f'{SHORT[c]} ({TIER[c]})', fontsize=8.5)
        ax.set_xlabel('Epoch')
        if k % 4 == 0:
            ax.set_ylabel('Validation balanced accuracy (%)')
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes.flat[-1].axis('off')
    fig.legend(handles=[Line2D([], [], color=DARK, linewidth=1.2, label='lesion-aware protocol'),
                        Line2D([], [], color=MID, linewidth=1.2, linestyle='--', label='image-level protocol'),
                        Line2D([], [], color=DARK, marker='o', linestyle='none', markersize=4,
                               label='selected checkpoint')],
               loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.53, 0.0))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.95, bottom=0.17, wspace=0.50, hspace=0.50)
    if demo:
        watermark(fig)
    fig.savefig(out / 'figS1_training_curves.png')
    plt.close(fig)
    return made


def fig_split_overlap(stats, out, demo):
    aud = stats.get('split_audit')
    if not aud:
        return False
    leaked = [a for a in aud['arms'] if a['arm'] == 'leaked']
    clean = next((a for a in aud['arms'] if a['arm'] == 'clean'), None)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x, width = np.arange(len(leaked)), 0.36
    lc = [clean['val_images_with_lesion_in_train_pct'] if clean else 0.0] * len(leaked)
    ll = [a['val_images_with_lesion_in_train_pct'] for a in leaked]
    ax.bar(x - width / 2, lc, width, color='white', edgecolor=DARK, linewidth=0.8, label='Lesion-aware protocol')
    ax.bar(x + width / 2, ll, width, color=DARK, edgecolor=DARK, linewidth=0.8, label='Image-level protocol')
    for xi, v in zip(x + width / 2, ll):
        ax.text(xi, v + 1.0, f'{v:.1f}', ha='center', va='bottom', fontsize=8.5)
    for xi, v in zip(x - width / 2, lc):
        ax.text(xi, v + 1.0, f'{v:.1f}', ha='center', va='bottom', fontsize=8.5)
    ax.set_xticks(x, [f'seed {a["seed"]}' for a in leaked])
    ax.set_ylabel('Validation images whose lesion\nalso appears in training (%)')
    ax.set_ylim(0, max(ll + [1.0]) * 1.22)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=1)
    ax.grid(True, axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.21, right=0.97, top=0.96, bottom=0.30)
    if demo:
        watermark(fig)
    fig.savefig(out / 'figx_split_overlap.png')
    plt.close(fig)
    return True


def fig_dap(out, demo):
    rs_path, bench_path = ROOT / 'results' / 'revision_stats.json', ROOT / 'results' / 'bench_robust.json'
    if not (rs_path.exists() and bench_path.exists()):
        print('  pruning ablation figure skipped: results/revision_stats.json or bench_robust.json missing')
        return False
    rs, bench = json.load(open(rs_path, encoding='utf-8')), json.load(open(bench_path, encoding='utf-8'))
    ratios = [0, 10, 20, 30]
    keys = [f'DAP-{r}%' for r in ratios]
    bkeys = [f'edgemamba_dap{r:02d}' for r in ratios]
    acc = [100 * rs['models'][k]['accuracy'] for k in keys]
    bal = [100 * rs['models'][k]['balanced_accuracy'] for k in keys]
    auc = [rs['models'][k]['macro_auc'] for k in keys]
    thr = [1000 * 4 / bench[b]['b4']['mean_ms'] for b in bkeys]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.1))
    axes[0].plot(ratios, acc, 'o-', color=DARK, linewidth=1.1, markersize=4.5, label='Accuracy')
    axes[0].plot(ratios, bal, 's--', color=MID, linewidth=1.1, markersize=4.5, label='Balanced accuracy')
    axes[0].set_xlabel('Pruning target ratio (%)')
    axes[0].set_ylabel('Performance (%)')
    axes[0].set_title('(a)', loc='left')
    axes[0].set_xticks(ratios)
    axes[0].grid(True, color=GRID, linewidth=0.6)
    axes[0].set_axisbelow(True)
    axes[1].plot(ratios, auc, 'o-', color=DARK, linewidth=1.1, markersize=4.5, label='Macro-averaged AUC')
    ax2 = axes[1].twinx()
    ax2.plot(ratios, thr, 's:', color=MID, linewidth=1.1, markersize=4.5, label='Throughput, batch of 4 (images/s)')
    ax2.spines['top'].set_visible(False)
    # the point of this panel is that throughput does not move: show a narrow band
    ax2.set_ylim(34.0, 35.8)
    ax2.set_yticks([34.0, 34.5, 35.0, 35.5])
    axes[1].set_xlabel('Pruning target ratio (%)')
    axes[1].set_ylabel('Macro-averaged AUC')
    ax2.set_ylabel('Throughput (images/s)')
    axes[1].set_title('(b)', loc='left')
    axes[1].set_xticks(ratios)
    l0, la0 = axes[0].get_legend_handles_labels()
    l1, la1 = axes[1].get_legend_handles_labels()
    l2, la2 = ax2.get_legend_handles_labels()
    fig.legend(l0 + l1 + l2, la0 + la1 + la2, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    axes[1].grid(True, color=GRID, linewidth=0.6)
    axes[1].set_axisbelow(True)
    fig.subplots_adjust(left=0.10, right=0.89, top=0.93, bottom=0.27, wspace=0.62)
    if demo:
        watermark(fig)
    fig.savefig(out / 'fig5_dap.png')
    plt.close(fig)
    return True


# ---------------------------------------------------------------- main
def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--demo', action='store_true', help='invented data, watermarked, written to results/rev_demo')
    ap.add_argument('--seed', type=int, default=42, help='seed shown in the confusion matrices and training curves')
    args = ap.parse_args()
    out = ROOT / 'results' / ('rev_demo' if args.demo else 'rev')
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        stats, runs, preds, history = load_demo(np.random.RandomState(0))
        (out / 'README.txt').write_text(
            'Every file in this folder was drawn from INVENTED data (python scripts/35_figures.py --demo).\n'
            'They exist only to check the layout. Do not use any of them in the manuscript.\n', encoding='utf-8')
    else:
        if not (RES / 'revision_stats_v2.json').exists():
            raise SystemExit(f'{RES / "revision_stats_v2.json"} not found: run scripts/34_revision_stats.py first, '
                             'or use --demo for a layout test')
        stats, runs, preds, history = load_real()

    made = []
    fig_inflation(stats, out, args.demo); made.append('fig2_inflation.png')
    fig_benchmark(stats, out, args.demo); made.append('fig3_benchmark.png')
    s = fig_confusion(runs, preds, args.seed, out, args.demo)
    if s is not None:
        made += ['fig4_confusion.png', 'fig4_confusion_pair.png']
        print(f'  confusion matrices use {SHORT["edge"]}, seed {s}')
    if fig_curves(runs, history, args.seed, out, args.demo):
        made.append('figS1_training_curves.png')
    if fig_split_overlap(stats, out, args.demo):
        made.append('figx_split_overlap.png')
    if fig_dap(out, args.demo):
        made.append('fig5_dap.png')
    print(f'{len(made)} figure(s) written to {out.relative_to(ROOT)}' + (' (INVENTED DATA)' if args.demo else ''))
    for m in made:
        print('  ', m)


if __name__ == '__main__':
    main()
