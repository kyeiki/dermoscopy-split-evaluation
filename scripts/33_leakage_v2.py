# scripts/33_leakage_v2.py
"""Revision experiment: leakage A/B with a LOCKED test set,
all model configurations, multiple seeds.

Design
  Locked test set : data/processed/images/test + labels_test.csv. Neither arm
                    ever uses it for training, validation or selection.
  Clean arm       : the existing lesion-aware split in data/processed.
  Leaked arm      : per seed, a stratified image-level random split of the SAME
                    non-test images (clean train + clean val) into train/val.
                    No test image or test lesion enters either subset.
  Models          : Edge-VMamba (pruning off) and three CNN baselines, each
                    from scratch and with ImageNet initialisation.
  Training        : unchanged scripts/04_train.py + configs/config.yaml.
  Evaluation      : deterministic fp32 forward pass of the validation-selected
                    checkpoint on the locked test set and on the arm's own
                    validation set. Per-image probabilities are stored.

Usage (from the project root)
  python scripts/33_leakage_v2.py audit
  python scripts/33_leakage_v2.py run [--seeds 42 123 2024] [--configs all] [--arms clean leaked]
  python scripts/33_leakage_v2.py run --smoke
  python scripts/33_leakage_v2.py status [--smoke]

Resume-safe: a run whose results/leak_v2/runs/<key>.json exists is skipped.
A failed run is recorded under results/leak_v2/failed/ and the queue continues.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLEAN_DIR = ROOT / 'data' / 'processed'
LEAK_ROOT = ROOT / 'data' / 'leak_v2'
CONFIG_PATH = ROOT / 'configs' / 'config.yaml'
LEAK_CFG_DIR = ROOT / 'configs' / 'leak_v2'
DEFAULT_SEEDS = [42, 123, 2024]
# 9,011 non-test images -> ~1,001 validation images, matching the clean arm's 991
VAL_FRAC = 0.1111
SPLITS = ('train', 'val', 'test')

# key, model_key, extra arguments for 04_train.py, label
CONFIGS = [
    ('mnv3_scratch', 'mobilenetv3_small', ['--scratch'], 'MobileNetV3-S scratch'),
    ('resnet_scratch', 'resnet18', ['--scratch'], 'ResNet18 scratch'),
    ('effnet_scratch', 'efficientnet_lite0', ['--scratch'], 'EfficientNet-B0 scratch'),
    ('mnv3_tl', 'mobilenetv3_small', [], 'MobileNetV3-S ImageNet'),
    ('resnet_tl', 'resnet18', [], 'ResNet18 ImageNet'),
    ('effnet_tl', 'efficientnet_lite0', [], 'EfficientNet-B0 ImageNet'),
    ('edge', 'edgemamba', ['--target-ratio', '0.0'], 'Edge-VMamba (DAP off)'),
]
CONFIG_BY_KEY = {c[0]: c for c in CONFIGS}
GROUPS = {
    'all': [c[0] for c in CONFIGS],
    'cnn': [c[0] for c in CONFIGS if c[0] != 'edge'],
    'cnn_scratch': ['mnv3_scratch', 'resnet_scratch', 'effnet_scratch'],
    'cnn_tl': ['mnv3_tl', 'resnet_tl', 'effnet_tl'],
    'edge': ['edge'],
}


def log(msg):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)


# --------------------------------------------------------------------------
# splits and audit
# --------------------------------------------------------------------------
def _read(d, s):
    df = pd.read_csv(Path(d) / f'labels_{s}.csv')
    for c in ('image', 'label', 'lesion_id'):
        assert c in df.columns, f'{d}/labels_{s}.csv lacks column {c}'
    return df


def clean_tables():
    tables = {s: _read(CLEAN_DIR, s) for s in SPLITS}
    pool = pd.concat(tables.values(), ignore_index=True)
    if (len(pool) != 10015 or not pool.image.is_unique or pool.lesion_id.isna().any()
            or pool.lesion_id.nunique() != 7470 or len(tables['test']) != 1004
            or tables['test'].lesion_id.nunique() != 748
            or sum(df.lesion_id.nunique() for df in tables.values()) != 7470):
        raise ValueError('Expected the complete, lesion-disjoint HAM10000 split. Check preprocessing.')
    for split, df in tables.items():
        for name in df.image:
            path = CLEAN_DIR / 'images' / split / name
            if not path.is_file():
                raise FileNotFoundError(f'Missing preprocessed image: {path}')
    return tables


def audit_split(tr, va, te):
    """Count images, lesions and every kind of overlap between the subsets."""
    ti, vi, ei = set(tr.image), set(va.image), set(te.image)
    tl, vl, el = set(tr.lesion_id), set(va.lesion_id), set(te.lesion_id)

    def part(df):
        return {'images': int(len(df)), 'lesions': int(df.lesion_id.nunique()),
                'per_class': {k: int(v) for k, v in df.label.value_counts().sort_index().items()}}

    n_val_seen = int(va.lesion_id.isin(tl).sum())
    n_tr_seen = int(tr.lesion_id.isin(vl).sum())
    n_te_img = len(ei & (ti | vi))
    n_te_les_img = int(te.lesion_id.isin(tl | vl).sum())
    n_te_les = len(el & (tl | vl))
    return {
        'train': part(tr), 'val': part(va), 'test': part(te),
        'shared_images_train_val': len(ti & vi),
        'shared_lesions_train_val': len(tl & vl),
        'val_images_with_lesion_in_train': n_val_seen,
        'val_images_with_lesion_in_train_pct': round(100.0 * n_val_seen / max(1, len(va)), 2),
        'train_images_with_lesion_in_val': n_tr_seen,
        'test_images_in_train_or_val': n_te_img,
        'test_images_with_lesion_in_train_or_val': n_te_les_img,
        'test_lesions_shared_with_train_or_val': n_te_les,
        'ok_test_disjoint': bool(n_te_img == 0 and n_te_les == 0),
    }


def _link(src, dst):
    """Hard link, else symlink, else copy."""
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    try:
        os.symlink(src, dst)
        return
    except OSError:
        pass
    shutil.copy2(src, dst)


def build_leaked_split(seed, clean):
    """Stratified image-level split of the non-test pool for one seed."""
    out = LEAK_ROOT / f'seed_{seed}'
    test = clean['test']
    pool = pd.concat([clean['train'], clean['val']], ignore_index=True)
    assert pool.image.is_unique, 'duplicate image names in the non-test pool'
    assert not (set(pool.image) & set(test.image)), 'test image found in the non-test pool'
    assert not (set(pool.lesion_id) & set(test.lesion_id)), 'test lesion found in the non-test pool'
    src = {row.image: CLEAN_DIR / 'images' / s / row.image
           for s in ('train', 'val') for row in clean[s].itertuples()}

    rng = np.random.RandomState(seed)
    tr_parts, va_parts = [], []
    for _, group in pool.groupby('label', sort=True):
        idx = rng.permutation(len(group))
        n_val = max(1, int(round(VAL_FRAC * len(group))))
        va_parts.append(group.iloc[idx[:n_val]])
        tr_parts.append(group.iloc[idx[n_val:]])
    tr = pd.concat(tr_parts).reset_index(drop=True)
    va = pd.concat(va_parts).reset_index(drop=True)

    # the leaked split must be an exact partition of the pool and never touch the test set
    assert len(tr) + len(va) == len(pool)
    assert not (set(tr.image) & set(va.image))
    assert set(tr.image) | set(va.image) == set(pool.image)
    assert not ((set(tr.image) | set(va.image)) & set(test.image))
    assert not ((set(tr.lesion_id) | set(va.lesion_id)) & set(test.lesion_id))

    out.mkdir(parents=True, exist_ok=True)
    for s, df in (('train', tr), ('val', va)):
        df.to_csv(out / f'labels_{s}.csv', index=False)
        img_dir = out / 'images' / s
        img_dir.mkdir(parents=True, exist_ok=True)
        for name in df.image:
            if not (img_dir / name).exists():
                _link(src[name], img_dir / name)
    shutil.copyfile(CLEAN_DIR / 'labels_test.csv', out / 'labels_test.csv')
    return audit_split(tr, va, test)


def write_leak_config(seed):
    """config.yaml with processed_dir pointing at the leaked split of this seed."""
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    cfg['dataset']['processed_dir'] = f'./data/leak_v2/seed_{seed}'
    LEAK_CFG_DIR.mkdir(parents=True, exist_ok=True)
    path = LEAK_CFG_DIR / f'seed_{seed}.yaml'
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def print_audit_table(audits):
    cols = [('images', 'Images'), ('lesions', 'Lesions')]
    print('\n=== Split composition ===')
    print(f"{'arm':8s} {'seed':5s} | {'train img':>9s} {'train les':>9s} | {'val img':>7s} {'val les':>7s} | "
          f"{'val img, lesion in train':>24s} | {'test img in train/val':>21s} | ok")
    for arm, seed, a in audits:
        tr, va = a['train'], a['val']
        seen = f"{a['val_images_with_lesion_in_train']} ({a['val_images_with_lesion_in_train_pct']:.1f}%)"
        print(f"{arm:8s} {str(seed):5s} | {tr[cols[0][0]]:9d} {tr[cols[1][0]]:9d} | {va[cols[0][0]]:7d} {va[cols[1][0]]:7d} | "
              f"{seen:>24s} | {a['test_images_in_train_or_val']:21d} | {'YES' if a['ok_test_disjoint'] else 'NO'}")
    te = audits[0][2]['test']
    print(f"locked test set: {te[cols[0][0]]} images, {te[cols[1][0]]} lesions")


def do_audit(seeds):
    clean = clean_tables()
    audits = [('clean', '-', audit_split(clean['train'], clean['val'], clean['test']))]
    for s in seeds:
        audits.append(('leaked', s, build_leaked_split(s, clean)))
    print_audit_table(audits)
    bad = [a for a in audits if not a[2]['ok_test_disjoint']]
    out = ROOT / 'results' / 'leak_v2' / 'split_audit.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {'created': datetime.now().isoformat(timespec='seconds'), 'val_frac_of_pool': VAL_FRAC,
               'arms': [{'arm': a, 'seed': (None if s == '-' else int(s)), **au} for a, s, au in audits]}
    with open(out, 'w') as f:
        json.dump(payload, f, indent=2)
    log(f'audit written to {out.relative_to(ROOT)}')
    if bad:
        raise SystemExit('AUDIT FAILED: a split touches the locked test set')
    log('AUDIT PASSED: no test image or test lesion appears in any training or validation set')


# --------------------------------------------------------------------------
# training and evaluation of one run
# --------------------------------------------------------------------------
def launch_train(model_key, extra, tag, seed, cfg_path, smoke, log_path):
    exp = f'{model_key}_{tag}'
    if '--target-ratio' in extra:
        ratio = float(extra[extra.index('--target-ratio') + 1])
        exp += f'_pr{ratio:.2f}'
    exp += f'_s{seed}'
    cmd = [sys.executable, str(ROOT / 'scripts' / '04_train.py'),
           '--config', str(cfg_path), '--tag', tag, '--seed', str(seed)]
    if model_key != 'edgemamba':
        cmd += ['--model', model_key]
    cmd += list(extra)
    if smoke:
        cmd += ['--epochs', '1', '--limit', '160']
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
               PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, 'w', encoding='utf-8') as lf:
        lf.write(' '.join(cmd) + '\n')
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', env=env)
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        rc = proc.wait()
    return rc, exp, time.time() - t0


def _newest(base, exp, t_start, marker):
    cands = [p for p in Path(base).glob(f'{exp}_2*')
             if p.is_dir() and (p / marker).exists() and p.stat().st_mtime >= t_start - 120]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def read_history(log_dir):
    h = pd.read_csv(Path(log_dir) / 'epoch_history.csv')
    h = h.dropna(subset=['val_balanced_accuracy'])
    if h.empty:
        raise RuntimeError('epoch history has no finite validation entry')
    best = h.iloc[int(np.argmax(h.val_balanced_accuracy.values))]  # first maximum, as in training
    f = lambda k: float(best[k]) if k in best and pd.notna(best[k]) else None  # noqa: E731
    return {'epochs_run': int(len(h)), 'best_epoch': int(best['epoch']),
            'train_seconds_total': round(float(h.epoch_seconds.sum()), 1),
            'seconds_per_epoch_mean': round(float(h.epoch_seconds.mean()), 1),
            'alloc_peak_gb': round(float(h.vram_peak_gb.max()), 4),
            'val_trainlog': {'loss': f('val_loss'), 'accuracy': f('val_accuracy'),
                             'balanced_accuracy': f('val_balanced_accuracy'), 'auc': f('val_auc')}}


def per_class_metrics(probs, labels, classes):
    from sklearn.metrics import (average_precision_score, confusion_matrix, roc_auc_score,
                                 precision_recall_fscore_support)
    pred = probs.argmax(1)
    cm = confusion_matrix(labels, pred, labels=list(range(len(classes))))
    pr, rc, f1, sup = precision_recall_fscore_support(labels, pred, labels=list(range(len(classes))),
                                                      zero_division=0)
    fp = cm.sum(0) - np.diag(cm)
    fn = cm.sum(1) - np.diag(cm)
    tp = np.diag(cm)
    tn = cm.sum() - tp - fp - fn
    rows = {}
    for i, c in enumerate(classes):
        rows[c] = {'precision': float(pr[i]), 'recall': float(rc[i]), 'f1': float(f1[i]),
                   'sensitivity': float(tp[i] / max(tp[i] + fn[i], 1)),
                   'specificity': float(tn[i] / max(tn[i] + fp[i], 1)),
                   'roc_auc': float(roc_auc_score(labels == i, probs[:, i])),
                   'pr_auc': float(average_precision_score(labels == i, probs[:, i])),
                   'support': int(sup[i])}
    return rows, cm


def ece(probs, labels, bins=10):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == labels).astype(float)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def metrics_block(probs, labels, classes):
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    pred = probs.argmax(1)
    pc, cm = per_class_metrics(probs, labels, classes)
    return {'n': int(len(labels)),
            'accuracy': float((pred == labels).mean()),
            'balanced_accuracy': float(balanced_accuracy_score(labels, pred)),
            'macro_auc': float(roc_auc_score(labels, probs, multi_class='ovr', average='macro')),
            'macro_f1': float(f1_score(labels, pred, average='macro')),
            'weighted_f1': float(f1_score(labels, pred, average='weighted')),
            'ece_10bin': ece(probs, labels),
            'per_class': pc, 'confusion_matrix': cm.tolist()}


def environment_info(torch):
    info = {'python': sys.version.split()[0], 'platform': platform.platform(),
            'machine': platform.machine(), 'processor': platform.processor(),
            'hostname': 'redacted', 'torch': torch.__version__,
            'cudnn': torch.backends.cudnn.version(), 'cuda_available': torch.cuda.is_available()}
    if torch.cuda.is_available():
        info.update({'gpu': torch.cuda.get_device_name(0),
                     'gpu_total_mem_gb': round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2),
                     'cuda_runtime': torch.version.cuda})
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=20)
        info['driver'] = q.stdout.strip().splitlines()[0] if q.stdout.strip() else None
    except Exception:  # noqa: BLE001
        info['driver'] = None
    return info


def evaluate_checkpoint(model_key, ckpt_path, datasets, limit):
    """Deterministic fp32 predictions; same procedure as scripts/11_clinical_stats.py."""
    import torch
    from torch.utils.data import DataLoader
    from utils.data import ISIC2018_CLASSES, ISICDataset, build_transforms
    from utils.model import build_any
    from utils.benchmark import count_params

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model, _ = build_any(ckpt['config'], ckpt.get('model_key', model_key),
                         pretrained=(model_key == 'edgemamba'))
    model.to(device).eval()
    model.load_state_dict(ckpt['model_state_dict'])
    out = {}
    for name, (img_dir, labels_csv) in datasets.items():
        ds = ISICDataset(img_dir, labels_csv, transform=build_transforms(224, train=False))
        if limit:
            ds = ds.stratified_subset(limit, seed=0)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
        probs, labels, files = [], [], list(ds.df['image'])
        with torch.no_grad():
            for x, y in loader:
                probs.append(torch.softmax(model(x.to(device)).float(), dim=1).cpu().numpy())
                labels.append(np.asarray(y))
        probs, labels = np.concatenate(probs), np.concatenate(labels)
        out[name] = {'probs': probs, 'labels': labels, 'files': files}
    out['params_M'] = round(count_params(model) / 1e6, 3)
    return out


def run_one(cfg, arm, seed, args, out_dir):
    import torch
    from utils.data import ISIC2018_CLASSES

    key, model_key, extra, label = cfg
    run_key = f'{key}_s{seed}_{arm}'
    rec_path = out_dir / 'runs' / f'{run_key}.json'
    if rec_path.exists():
        return 'done', 0.0
    if arm == 'leaked':
        cfg_path = write_leak_config(seed)
    else:
        cfg_path = CONFIG_PATH
    tag = ('smoke_' if args.smoke else '') + f'lv2_{key}_{arm}'
    log_path = out_dir / 'train_logs' / f'{run_key}.log'

    log(f'>>> {run_key} ({label}) training starts')
    rc, exp, train_wall = launch_train(model_key, extra, tag, seed, cfg_path, args.smoke, log_path)
    if rc != 0:
        fail_dir = out_dir / 'failed'
        fail_dir.mkdir(parents=True, exist_ok=True)
        tail = log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-40:]
        (fail_dir / f'{run_key}.txt').write_text('\n'.join(tail), encoding='utf-8')
        log(f'XXX {run_key} FAILED (exit {rc}); tail of log kept in {fail_dir.name}/{run_key}.txt')
        return 'failed', train_wall

    t_train = time.time() - train_wall
    ckpt_dir = _newest(ROOT / 'models', exp, t_train, 'best.pth')
    log_dir = _newest(ROOT / 'logs', exp, t_train, 'epoch_history.csv')
    if ckpt_dir is None or log_dir is None:
        raise RuntimeError(f'run directories for {exp} not found after training')

    hist = read_history(log_dir)
    if arm == 'leaked':
        val_img, val_csv = LEAK_ROOT / f'seed_{seed}' / 'images' / 'val', LEAK_ROOT / f'seed_{seed}' / 'labels_val.csv'
    else:
        val_img, val_csv = CLEAN_DIR / 'images' / 'val', CLEAN_DIR / 'labels_val.csv'
    sets = {'test': (CLEAN_DIR / 'images' / 'test', CLEAN_DIR / 'labels_test.csv'),
            'val': (val_img, val_csv)}
    res = evaluate_checkpoint(model_key, ckpt_dir / 'best.pth', sets,
                              limit=(112 if args.smoke else None))

    (out_dir / 'preds').mkdir(parents=True, exist_ok=True)
    for name in ('test', 'val'):
        r = res[name]
        df = pd.DataFrame({'image': r['files'], 'y_true': r['labels'],
                           **{f'p_{c}': r['probs'][:, i] for i, c in enumerate(ISIC2018_CLASSES)},
                           'y_pred': r['probs'].argmax(1)})
        df.to_csv(out_dir / 'preds' / f'{run_key}_{name}.csv', index=False)

    rec = {'key': run_key, 'config': key, 'label': label, 'arm': arm, 'seed': int(seed),
           'model_key': model_key, 'pretrained': (model_key != 'edgemamba' and '--scratch' not in extra),
           'extra_args': extra, 'smoke': bool(args.smoke),
           'run_name': ckpt_dir.name, 'checkpoint': (ckpt_dir / 'best.pth').relative_to(ROOT).as_posix(),   # '/' on every platform
           'config_file': Path(cfg_path).relative_to(ROOT).as_posix(), **hist,
           'val': metrics_block(res['val']['probs'], res['val']['labels'], ISIC2018_CLASSES),
           'test': metrics_block(res['test']['probs'], res['test']['labels'], ISIC2018_CLASSES),
           'params_M': res['params_M'], 'train_wall_seconds': round(train_wall, 1),
           'finished': datetime.now().isoformat(timespec='seconds')}
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rec_path, 'w') as f:
        json.dump(rec, f, indent=2)
    log(f"<<< {run_key} done in {train_wall / 3600:.2f} h | epochs {rec['epochs_run']} (best {rec['best_epoch']}) | "
        f"val acc {100 * rec['val']['accuracy']:.2f} bal {100 * rec['val']['balanced_accuracy']:.2f} | "
        f"test acc {100 * rec['test']['accuracy']:.2f} bal {100 * rec['test']['balanced_accuracy']:.2f} "
        f"auc {rec['test']['macro_auc']:.4f}")
    return 'ok', train_wall


def resolve_configs(names):
    keys = []
    for n in names:
        keys += GROUPS.get(n, [n])
    bad = [k for k in keys if k not in CONFIG_BY_KEY]
    if bad:
        raise SystemExit(f'unknown config(s): {bad}. Known: {list(CONFIG_BY_KEY)} or groups {list(GROUPS)}')
    seen, out = set(), []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def queue_plan(seeds, configs, arms):
    """CNN pairs first (cheap), Edge-VMamba last, seed by seed: every finished seed gives complete pairs."""
    cnn = [c for c in configs if c != 'edge']
    plan = []
    for s in seeds:
        for c in cnn + (['edge'] if 'edge' in configs else []):
            for arm in ('clean', 'leaked'):
                if arm in arms:
                    plan.append((c, arm, s))
    return plan


def do_run(args):
    out_dir = ROOT / 'results' / ('leak_v2_smoke' if args.smoke else 'leak_v2')
    seeds = args.seeds or DEFAULT_SEEDS
    configs = resolve_configs(args.configs or ['all'])
    arms = args.arms or ['clean', 'leaked']
    plan = queue_plan(seeds, configs, arms)
    if args.dry_run:
        for c, arm, s in plan:
            print(f'  {c}_s{s}_{arm}')
        log(f'{len(plan)} run(s) planned; output dir {out_dir.relative_to(ROOT)}')
        return
    do_audit(seeds)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available. Check the PyTorch build and the NVIDIA driver.')
    out_dir.mkdir(parents=True, exist_ok=True)
    env_path = out_dir / 'environment.json'
    if not env_path.exists() or args.smoke:
        with open(env_path, 'w') as f:
            json.dump(environment_info(torch), f, indent=2)
        log('environment: ' + json.dumps({k: v for k, v in json.load(open(env_path)).items()
                                          if k in ('gpu', 'torch', 'cuda_runtime', 'driver', 'processor', 'python')}))
    log(f'{len(plan)} run(s) in queue; output dir {out_dir.relative_to(ROOT)}'
        + (' | SMOKE MODE (1 epoch, 160 images)' if args.smoke else ''))
    tally = {'done': 0, 'ok': 0, 'failed': 0}
    t_queue = time.time()
    for i, (c, arm, s) in enumerate(plan, 1):
        status, _ = run_one(CONFIG_BY_KEY[c], arm, s, args, out_dir)
        tally[status] += 1
        if status == 'failed' and args.stop_on_fail:
            break
        if i < len(plan):
            time.sleep(2)
    with open(out_dir / 'progress.log', 'a', encoding='utf-8') as f:
        f.write(f'{datetime.now().isoformat(timespec="seconds")} queue finished: {json.dumps(tally)} '
                f'in {(time.time() - t_queue) / 3600:.2f} h\n')
    log(f'queue finished: {tally} in {(time.time() - t_queue) / 3600:.2f} h')
    if tally['failed']:
        log(f"failed run(s) are listed in {out_dir.relative_to(ROOT) / 'failed'}; fix the cause and rerun the same command")


def do_status(args):
    out_dir = ROOT / 'results' / ('leak_v2_smoke' if args.smoke else 'leak_v2')
    seeds = args.seeds or DEFAULT_SEEDS
    configs = resolve_configs(args.configs or ['all'])
    arms = args.arms or ['clean', 'leaked']
    print(f"\n=== Status ({out_dir.relative_to(ROOT)}) ===")
    print(f"{'run key':28s} {'state':8s} {'ep':>3s} {'val acc':>8s} {'val bal':>8s} {'test acc':>9s} {'test bal':>9s} {'auc':>7s} {'hours':>6s}")
    counts = {}
    for c, arm, s in queue_plan(seeds, configs, arms):
        k = f'{c}_s{s}_{arm}'
        rec = out_dir / 'runs' / f'{k}.json'
        if rec.exists():
            r = json.load(open(rec))
            state = 'done'
            line = (f"{r['epochs_run']:3d} {100 * r['val']['accuracy']:8.2f} {100 * r['val']['balanced_accuracy']:8.2f} "
                    f"{100 * r['test']['accuracy']:9.2f} {100 * r['test']['balanced_accuracy']:9.2f} "
                    f"{r['test']['macro_auc']:7.4f} {r['train_wall_seconds'] / 3600:6.2f}")
        elif (out_dir / 'failed' / f'{k}.txt').exists():
            state, line = 'failed', ''
        else:
            state, line = 'pending', ''
        counts[state] = counts.get(state, 0) + 1
        print(f'{k:28s} {state:8s} {line}')
    print('summary: ' + json.dumps(counts))


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('audit', help='build and audit the leaked splits')
    a.add_argument('--seeds', nargs='+', type=int, default=None)
    r = sub.add_parser('run', help='run the queue (resume-safe)')
    r.add_argument('--seeds', nargs='+', type=int, default=None)
    r.add_argument('--configs', nargs='+', default=None, help=f'keys or groups {list(GROUPS)}')
    r.add_argument('--arms', nargs='+', default=None, choices=['clean', 'leaked'])
    r.add_argument('--dry-run', action='store_true')
    r.add_argument('--smoke', action='store_true', help='1 epoch on 160 images, outputs to results/leak_v2_smoke')
    r.add_argument('--stop-on-fail', action='store_true')
    s = sub.add_parser('status', help='list run states')
    s.add_argument('--seeds', nargs='+', type=int, default=None)
    s.add_argument('--configs', nargs='+', default=None)
    s.add_argument('--arms', nargs='+', default=None, choices=['clean', 'leaked'])
    s.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.cmd == 'audit':
        do_audit(args.seeds or DEFAULT_SEEDS)
    elif args.cmd == 'run':
        do_run(args)
    else:
        do_status(args)


if __name__ == '__main__':
    main()
