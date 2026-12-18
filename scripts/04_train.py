# scripts/04_train.py
"""Training loop: EdgeVMamba + Dynamic Activation Pruning + AMP + grad accumulation.

Modes:
    default          uses data/processed (run 03_preprocess.py first)
    --smoke          tiny synthetic run to validate the whole pipeline (GPU)
    --data-source synthetic|processed   force dataset source
All metrics/logs are written under logs/<run_name>/ for AI analysis.
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.data import ISIC2018_CLASSES, ISICDataset, SyntheticSkinDataset, build_transforms
from utils.logger import ExperimentLogger
from utils.model import BASELINE_KEYS, build_any
from utils.pruning import DynamicActivationPruner, measure_vram_savings
from utils.vram_monitor import VRAMMonitor, get_vram_usage


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(config, smoke=False, data_source=None):
    ds_cfg = config['dataset']
    t_cfg = config['training']
    img_size = ds_cfg['img_size']
    # NOTE: images in data/processed were already CLAHE'd offline by
    # 03_preprocess.py; applying A.CLAHE again here would double-enhance.
    clahe = False

    source = data_source or ('synthetic' if smoke else ds_cfg.get('source', 'isic2018'))
    processed_dir = Path(ds_cfg.get('processed_dir', './data/processed'))
    if not processed_dir.is_absolute():
        processed_dir = ROOT / processed_dir

    if source == 'synthetic' and smoke:
        n_per_class = 24
        train_ds = SyntheticSkinDataset(n_per_class=n_per_class, img_size=img_size,
                                        n_classes=ds_cfg['num_classes'], seed=42,
                                        transform=build_transforms(img_size, train=True, use_clahe=False))
        val_ds = SyntheticSkinDataset(n_per_class=n_per_class, img_size=img_size,
                                      n_classes=ds_cfg['num_classes'], seed=1042,
                                      transform=build_transforms(img_size, train=False, use_clahe=False))
    elif source == 'synthetic':
        train_ds = SyntheticSkinDataset(n_per_class=64, img_size=img_size,
                                        n_classes=ds_cfg['num_classes'], seed=42,
                                        transform=build_transforms(img_size, train=True, use_clahe=False))
        val_ds = SyntheticSkinDataset(n_per_class=64, img_size=img_size,
                                      n_classes=ds_cfg['num_classes'], seed=1042,
                                      transform=build_transforms(img_size, train=False, use_clahe=False))
    else:
        labels_train = processed_dir / 'labels_train.csv'
        labels_val = processed_dir / 'labels_val.csv'
        if not labels_train.exists():
            raise FileNotFoundError(
                f"{labels_train} not found. Run: python scripts/03_preprocess.py "
                f"(or pass --smoke for synthetic data)")
        train_ds = ISICDataset(processed_dir / 'images' / 'train', labels_train,
                               transform=build_transforms(img_size, train=True, use_clahe=clahe))
        val_ds = ISICDataset(processed_dir / 'images' / 'val', labels_val,
                             transform=build_transforms(img_size, train=False, use_clahe=clahe))

    common = dict(batch_size=t_cfg['batch_size'],
                  num_workers=t_cfg.get('num_workers', 0),
                  pin_memory=bool(t_cfg.get('pin_memory', True)) and torch.cuda.is_available(),
                  persistent_workers=bool(t_cfg.get('num_workers', 0)) > 0,
                  prefetch_factor=2 if bool(t_cfg.get('num_workers', 0)) else None)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **common)
    val_common = dict(batch_size=t_cfg['batch_size'],
                      num_workers=t_cfg.get('num_workers', 0),
                      pin_memory=bool(t_cfg.get('pin_memory', True)) and torch.cuda.is_available())
    val_loader = DataLoader(val_ds, shuffle=False, **val_common)
    return train_loader, val_loader


def build_optimizer(config, model):
    name = config.get('optimizer', {}).get('name', 'Adafactor')
    t_cfg = config['training']
    try:
        if name == 'Adafactor':
            from transformers import Adafactor
            return Adafactor(model.parameters(), lr=t_cfg['lr'],
                             relative_step=False, scale_parameter=False,
                             warmup_init=False,
                             weight_decay=t_cfg.get('weight_decay', 0.0)), name
    except Exception as e:
        print(f"[optimizer] Adafactor unavailable ({e}); falling back to AdamW")
    opt = torch.optim.AdamW(model.parameters(), lr=t_cfg['lr'],
                            weight_decay=t_cfg.get('weight_decay', 0.0))
    return opt, 'AdamW'


def lr_lambda_factory(warmup, total):
    def fn(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        progress = (epoch - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return fn


def validate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_labels, all_probs = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).long()
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            total_loss += loss.item() * targets.size(0)
            probs = torch.softmax(outputs.float(), dim=1)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            all_labels.extend(targets.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
    avg_loss = total_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    balanced = 0.0
    auc = float('nan')
    try:
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score
        balanced = 100.0 * balanced_accuracy_score(all_labels, np.array(all_probs).argmax(1))
        if len(set(all_labels)) > 1:
            auc = float(roc_auc_score(all_labels, all_probs,
                                      multi_class='ovr', average='macro'))
    except Exception:
        pass
    return avg_loss, acc, balanced, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(ROOT / 'configs' / 'config.yaml'))
    ap.add_argument('--smoke', action='store_true', help='tiny synthetic validation run')
    ap.add_argument('--data-source', default=None, choices=[None, 'synthetic', 'processed'])
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--target-ratio', type=float, default=None,
                    help='override pruning target ratio (ablation runs)')
    ap.add_argument('--limit', type=int, default=None,
                    help='use only first N training images (quick real-data test)')
    ap.add_argument('--model', default=None,
                    choices=['edgemamba'] + list(BASELINE_KEYS),
                    help='model key (default: config model, EdgeVMamba)')
    ap.add_argument('--tag', default=None,
                    help='run tag for experiment bookkeeping (e.g. leak-clean)')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--no-pretrained', '--scratch', action='store_true', dest='no_pretrained',
                    help='disable ImageNet init for CNN baselines (train from scratch)')
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # smoke overrides
    if args.smoke:
        config['training'].update({'num_epochs': 3, 'batch_size': 4,
                                   'log_interval': 1, 'gradient_accumulation': 2,
                                   'warmup_epochs': 1, 'early_stop_patience': 99})
        config['pruning'].update({'rampup_epochs': 2})
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.target_ratio is not None:
        config['pruning']['target_ratio'] = args.target_ratio
        config['pruning']['initial_ratio'] = min(config['pruning']['initial_ratio'],
                                                 args.target_ratio)

    t_cfg = config['training']
    p_cfg = config['pruning']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True  # fixed-size conv -> faster
    if args.seed is not None:
        t_cfg['seed'] = args.seed
        config['training'] = t_cfg
    set_seed(t_cfg.get('seed', 42))

    exp_name = (args.model or 'edgemamba')  # canonical lowercase key for globs
    if args.tag:
        exp_name += f"_{args.tag}"
    if args.smoke:
        exp_name += '_smoke'
    if args.target_ratio is not None:
        exp_name += f"_pr{args.target_ratio:.2f}"
    if args.seed is not None and args.tag:
        exp_name += f"_s{args.seed}"
    logger = ExperimentLogger(log_dir=config['logging']['log_dir'], experiment_name=exp_name)
    logger.save_config(config)
    vram_monitor = VRAMMonitor(log_file=str(logger.run_dir / "vram_timeseries.csv"))

    logger.log_event('start', {'device': str(device), 'smoke': args.smoke,
                               'vram_total_gb': get_vram_usage()['total'],
                               'torch': torch.__version__})

    # data
    train_loader, val_loader = build_loaders(config, smoke=args.smoke,
                                             data_source=args.data_source)
    if args.limit:
        # stratified subset (class-balanced), NOT df.head() which is
        # class-ordered and collapses training to a single class
        if hasattr(train_loader.dataset, 'stratified_subset'):
            sub = train_loader.dataset.stratified_subset(
                args.limit, seed=t_cfg.get('seed', 42))
        else:
            sub = train_loader.dataset
        train_loader = DataLoader(
            sub, batch_size=t_cfg['batch_size'], shuffle=True,
            num_workers=t_cfg.get('num_workers', 0),
            pin_memory=bool(t_cfg.get('pin_memory', True)) and device.type == 'cuda')
        counts = np.bincount(np.array(sub.labels), minlength=config['dataset']['num_classes']) \
            if hasattr(sub, 'labels') else None
        print(f"[limit] stratified subset: {len(sub)} images "
              f"(per-class: {counts.tolist() if counts is not None else 'n/a'})")
    logger.log_event('data', {'train': len(train_loader.dataset),
                              'val': len(val_loader.dataset),
                              'batch_size': t_cfg['batch_size']})

    # class weights
    class_weights = None
    if t_cfg.get('class_weights') and not args.smoke:
        try:
            labels = [y for _, y in train_loader.dataset]
            counts = np.bincount(np.array(labels), minlength=config['dataset']['num_classes'])
            weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
            class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
            logger.log_event('class_weights', {'counts': counts.tolist(),
                                               'weights': weights.tolist()})
        except Exception as e:
            print(f"[warn] class weights failed: {e}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # model (EdgeVMamba or CNN baseline; unified builder)
    model, model_key = build_any(config, args.model,
                                 pretrained=not args.no_pretrained)
    model = model.to(device)
    from utils.benchmark import count_params
    n_params = count_params(model)
    logger.log_event('model', {'model_key': model_key,
                               'pretrained': model_key == 'edgemamba'
                               or not args.no_pretrained,
                               'params_M': round(n_params / 1e6, 3),
                               'layers': config['model'].get('n_layers'),
                               'd_model': config['model'].get('d_model')})
    print(f"[model] {model_key} params: {n_params/1e6:.2f}M on {device}")

    # pruner
    pruner = DynamicActivationPruner(
        model,
        initial_ratio=p_cfg.get('initial_ratio', 0.1),
        target_ratio=p_cfg.get('target_ratio', 0.3),
        rampup_epochs=p_cfg.get('rampup_epochs', 5),
        use_ste=bool(p_cfg.get('use_ste', True)),
        hook_targets=p_cfg.get('hook_targets', ['MambaBlock']),
    )
    if p_cfg.get('enabled', True):
        pruner.attach_hooks()

    optimizer, opt_name = build_optimizer(config, model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(t_cfg.get('warmup_epochs', 5),
                                     t_cfg['num_epochs']))
    use_amp = bool(t_cfg.get('mixed_precision', True)) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    accum = max(1, int(t_cfg.get('gradient_accumulation', 1)))
    log_interval = int(config['logging'].get('log_interval', 10))
    save_interval = int(config['logging'].get('save_interval', 5))

    models_dir = Path(config.get('paths', {}).get('models_dir', './models'))
    if not models_dir.is_absolute():
        models_dir = ROOT / models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    # per-run checkpoint dir (unique via timestamped run_name)
    ckpt_dir = models_dir / logger.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_metric = -1.0
    epochs_no_improve = 0
    print(f"[train] device={device} amp={use_amp} opt={opt_name} "
          f"epochs={t_cfg['num_epochs']} accum={accum} "
          f"batches/epoch={len(train_loader)}")

    for epoch in range(t_cfg['num_epochs']):
        model.train()
        pruner.set_epoch(epoch)
        pruner.reset_stats()
        vram_monitor.reset_peak()
        t_start = time.time()

        running_loss, correct, total = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).long()

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss / accum).backward()

            if (batch_idx + 1) % accum == 0 or (batch_idx + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()
            correct += (outputs.argmax(1) == targets).sum().item()
            total += targets.size(0)

            if batch_idx % log_interval == 0:
                vram_stats = vram_monitor.log(epoch, batch_idx)
                logger.log_training_step(
                    epoch=epoch, batch=batch_idx, loss=loss.item(),
                    accuracy=100.0 * correct / max(1, total),
                    vram_used=vram_stats['used'],
                    lr=optimizer.param_groups[0]['lr'],
                    extra={'vram_peak_gb': vram_stats['peak']})
                # crash-safe periodic flush (every 100 logged rows)
                if len(logger.training_log) % 100 == 0:
                    pd.DataFrame(logger.training_log).to_csv(
                        logger.run_dir / "training_log.csv", index=False)
                print(f"E{epoch} B{batch_idx:04d}/{len(train_loader)} "
                      f"loss={loss.item():.4f} acc={100.0*correct/max(1,total):.1f}% "
                      f"vram={vram_stats['used']:.2f}GB peak={vram_stats['peak']:.2f}GB "
                      f"lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)

        train_loss = running_loss / max(1, len(train_loader))
        train_acc = 100.0 * correct / max(1, total)
        val_loss, val_acc, val_bal, val_auc = validate(
            model, val_loader, criterion, device, use_amp)
        vram_peak = vram_monitor.get_peak()
        epoch_secs = time.time() - t_start

        pstats = pruner.get_stats()
        logger.log_pruning_stats(epoch, pstats['target_ratio'],
                                 pstats['actual_ratio'],
                                 pstats['total_activations'],
                                 pstats['pruned_activations'])
        logger.log_epoch({
            'epoch': epoch,
            'train_loss': train_loss, 'train_accuracy': train_acc,
            'val_loss': val_loss, 'val_accuracy': val_acc,
            'val_balanced_accuracy': val_bal, 'val_auc': val_auc,
            'vram_peak_gb': vram_peak,
            'pruning_ratio_target': pstats['target_ratio'],
            'pruning_ratio_actual': pstats['actual_ratio'],
            'lr': optimizer.param_groups[0]['lr'],
            'epoch_seconds': round(epoch_secs, 1),
        })
        # incremental epoch history dump (crash-safe)
        pd.DataFrame(logger.epoch_history).to_csv(
            logger.run_dir / "epoch_history.csv", index=False)
        pd.DataFrame(logger.training_log).to_csv(
            logger.run_dir / "training_log.csv", index=False)

        ckpt = {'epoch': epoch, 'model_state_dict': model.state_dict(),
                'config': config, 'model_key': model_key,
                'run_name': logger.run_name,
                'val_balanced_accuracy': val_bal}
        torch.save(ckpt, ckpt_dir / 'last.pth')
        monitor_metric = val_bal if val_bal > 0 else val_acc
        if monitor_metric > best_metric:
            best_metric = monitor_metric
            torch.save(ckpt, ckpt_dir / 'best.pth')
            if args.tag is None:  # keep legacy default pointer
                torch.save(ckpt, models_dir / 'best.pth')
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        scheduler.step()
        if epochs_no_improve >= int(t_cfg.get('early_stop_patience', 10)):
            print(f"[early-stop] no improvement for {epochs_no_improve} epochs")
            logger.log_event('early_stop', {'epoch': epoch})
            break

    # finalize
    pruner.save_stats(logger.run_dir / "pruning_final.json")
    vram_monitor.save_summary(logger.run_dir / "vram_summary.json")
    if device.type == 'cuda':
        sample = torch.randn(1, 3, config['dataset']['img_size'],
                             config['dataset']['img_size'])
        savings = measure_vram_savings(model, device, sample, pruner)
        logger.log_event('vram_savings_ab', savings)
        print(f"[vram A/B] {savings}")
    logger.log_event('done', {'best_val_balanced_accuracy': best_metric})
    logger.save_all()
    torch.save({'epoch': len(logger.epoch_history) - 1,
                'model_state_dict': model.state_dict(),
                'config': config, 'model_key': model_key,
                'run_name': logger.run_name},
               ckpt_dir / 'last.pth')

    print("=" * 60)
    print(f"TRAINING DONE | run: {logger.run_name}")
    print(f"best val balanced acc: {best_metric:.2f}%")
    print(f"logs: {logger.run_dir}")
    print(f"checkpoints: {ckpt_dir / 'best.pth'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
