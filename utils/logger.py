# utils/logger.py
"""Structured experiment logger. All outputs are JSON/CSV/TXT for AI analysis."""
import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path


class ExperimentLogger:
    def __init__(self, log_dir: str = "./logs", experiment_name: str = "exp"):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = f"{experiment_name}_{self.timestamp}"
        self.run_dir = self.log_dir / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()
        self.training_log = []
        self.epoch_history = []
        self.pruning_stats = []
        self.metrics = {}
        self.events = []

    def _setup_logging(self):
        log_file = self.run_dir / "training.log"
        logger = logging.getLogger(self.run_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if logger.handlers:
            logger.handlers.clear()
        fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        self.logger = logger

    def log_event(self, event: str, data: dict = None):
        entry = {'timestamp': datetime.now().isoformat(),
                 'event': event, 'data': data or {}}
        self.events.append(entry)
        self.logger.info(f"EVENT {event} {json.dumps(data or {}, default=str)}")

    def log_training_step(self, epoch: int, batch: int, loss: float,
                          accuracy: float, vram_used: float, lr: float,
                          extra: dict = None):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'epoch': epoch,
            'batch': batch,
            'loss': float(loss),
            'accuracy': float(accuracy),
            'vram_used_gb': float(vram_used),
            'learning_rate': float(lr),
        }
        if extra:
            entry.update(extra)
        self.training_log.append(entry)

    def log_epoch(self, row: dict):
        """One row per epoch: train/val metrics, pruning, vram, timing."""
        row = dict(row)
        row['timestamp'] = datetime.now().isoformat()
        self.epoch_history.append(row)
        phase = row.pop('phase', 'train')
        self.metrics[f"{phase}_epoch_{row.get('epoch', len(self.epoch_history)-1)}"] = row
        self.logger.info(
            f"EPOCH {row.get('epoch')} | "
            f"train_loss={row.get('train_loss', float('nan')):.4f} "
            f"train_acc={row.get('train_accuracy', float('nan')):.2f}% | "
            f"val_loss={row.get('val_loss', float('nan')):.4f} "
            f"val_acc={row.get('val_accuracy', float('nan')):.2f}% "
            f"val_balanced_acc={row.get('val_balanced_accuracy', float('nan')):.2f}% "
            f"val_auc={row.get('val_auc', float('nan')):.4f} | "
            f"pruning={row.get('pruning_ratio_actual', 0):.2%} "
            f"vram_peak={row.get('vram_peak_gb', 0):.2f}GB"
        )

    def log_pruning_stats(self, epoch: int, target_ratio: float,
                          actual_ratio: float, total_activations: int,
                          pruned_activations: int):
        entry = {
            'epoch': epoch,
            'target_ratio': float(target_ratio),
            'actual_ratio': float(actual_ratio),
            'total_activations': int(total_activations),
            'pruned_activations': int(pruned_activations),
            'pruning_efficiency': float(actual_ratio),
        }
        self.pruning_stats.append(entry)

    def log_metrics(self, metrics: dict, phase: str = "train"):
        key = f"{phase}_epoch_{metrics.get('epoch', 'final')}"
        self.metrics[key] = metrics

    def save_config(self, config: dict):
        with open(self.run_dir / "config_used.yaml", 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, default=str)

    def save_all(self):
        import pandas as pd

        # training log
        with open(self.run_dir / "training_log.json", 'w') as f:
            json.dump(self.training_log, f, indent=2)
        if self.training_log:
            pd.DataFrame(self.training_log).to_csv(
                self.run_dir / "training_log.csv", index=False)

        # epoch history
        with open(self.run_dir / "epoch_history.json", 'w') as f:
            json.dump(self.epoch_history, f, indent=2)
        if self.epoch_history:
            pd.DataFrame(self.epoch_history).to_csv(
                self.run_dir / "epoch_history.csv", index=False)

        # pruning stats
        with open(self.run_dir / "pruning_stats.json", 'w') as f:
            json.dump(self.pruning_stats, f, indent=2)

        # events
        with open(self.run_dir / "events.json", 'w') as f:
            json.dump(self.events, f, indent=2)

        # metrics
        with open(self.run_dir / "metrics.json", 'w') as f:
            json.dump(self.metrics, f, indent=2, default=str)

        # environment snapshot
        env = {
            'python': sys.version,
            'platform': platform.platform(),
            'machine': platform.machine(),
            'run_name': self.run_name,
        }
        try:
            import torch
            env['torch'] = torch.__version__
            env['cuda_available'] = torch.cuda.is_available()
            if torch.cuda.is_available():
                env['gpu'] = torch.cuda.get_device_name(0)
                env['gpu_vram_gb'] = round(
                    torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
        except Exception:
            pass
        with open(self.run_dir / "environment.json", 'w') as f:
            json.dump(env, f, indent=2, default=str)

        self._save_summary(self.run_dir / "experiment_summary.txt")
        self.logger.info(f"all logs saved to: {self.run_dir}")

    def _save_summary(self, filepath: Path):
        import pandas as pd
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("EXPERIMENT SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Experiment: {self.run_name}\n")
            f.write(f"Timestamp: {self.timestamp}\n\n")

            f.write("TRAINING OVERVIEW\n")
            f.write("-" * 40 + "\n")
            if self.training_log:
                df = pd.DataFrame(self.training_log)
                f.write(f"Total logged batches: {len(df)}\n")
                f.write(f"Avg loss: {df['loss'].mean():.4f}\n")
                f.write(f"Avg accuracy: {df['accuracy'].mean():.2f}%\n")
                if 'vram_used_gb' in df:
                    f.write(f"Avg VRAM: {df['vram_used_gb'].mean():.2f} GB\n")
            if self.epoch_history:
                edf = pd.DataFrame(self.epoch_history)
                f.write(f"Epochs completed: {len(edf)}\n")
                for col in ['train_loss', 'train_accuracy', 'val_loss',
                            'val_accuracy', 'val_balanced_accuracy', 'val_auc',
                            'vram_peak_gb', 'pruning_ratio_actual']:
                    if col in edf:
                        f.write(f"last {col}: {edf[col].iloc[-1]}\n")

            f.write("\nPRUNING OVERVIEW\n")
            f.write("-" * 40 + "\n")
            if self.pruning_stats:
                pdf = pd.DataFrame(self.pruning_stats)
                f.write(f"Avg target ratio: {pdf['target_ratio'].mean():.2%}\n")
                f.write(f"Avg actual ratio: {pdf['actual_ratio'].mean():.2%}\n")

            f.write("\nFINAL METRICS\n")
            f.write("-" * 40 + "\n")
            for key, value in list(self.metrics.items())[-5:]:
                f.write(f"{key}: {value}\n")

            f.write("\nEVENTS\n")
            f.write("-" * 40 + "\n")
            for e in self.events[-10:]:
                f.write(f"{e['timestamp']} {e['event']}\n")

            f.write("\n" + "=" * 60 + "\n")
