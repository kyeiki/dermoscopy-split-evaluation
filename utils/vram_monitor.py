# utils/vram_monitor.py
"""VRAM monitoring with pynvml (fallback: torch.cuda) and time-series CSV log."""
import csv
import json
from datetime import datetime
from pathlib import Path

import torch

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    _NVML_OK = True
except Exception:
    _NVML_OK = False


def get_vram_usage():
    """Return VRAM stats in GB (pynvml -> torch fallback -> zeros)."""
    stats = {'used': 0.0, 'total': 0.0, 'free': 0.0, 'peak': 0.0, 'source': 'none'}
    if _NVML_OK:
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
            stats.update({
                'used': info.used / 1024**3,
                'total': info.total / 1024**3,
                'free': info.free / 1024**3,
                'source': 'pynvml',
            })
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            if stats['source'] == 'none':
                stats.update({
                    'used': (total_b - free_b) / 1024**3,
                    'total': total_b / 1024**3,
                    'free': free_b / 1024**3,
                    'source': 'torch',
                })
            stats['peak'] = torch.cuda.max_memory_allocated() / 1024**3
        except Exception:
            pass
    return stats


class VRAMMonitor:
    """Time-series VRAM logger -> CSV."""

    def __init__(self, log_file: str = "./logs/vram_timeseries.csv"):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_data = []
        with open(self.log_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'epoch', 'batch',
                             'vram_used_gb', 'vram_peak_gb', 'vram_free_gb'])

    def get_stats(self):
        return get_vram_usage()

    def log(self, epoch: int, batch: int):
        stats = get_vram_usage()
        entry = {
            'timestamp': datetime.now().isoformat(),
            'epoch': epoch,
            'batch': batch,
            'vram_used_gb': stats['used'],
            'vram_peak_gb': stats['peak'],
            'vram_free_gb': stats['free'],
        }
        self.log_data.append(entry)
        with open(self.log_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([entry['timestamp'], epoch, batch,
                             stats['used'], stats['peak'], stats['free']])
        return stats

    def reset_peak(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def get_peak(self):
        return torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0

    def save_summary(self, filepath):
        if not self.log_data:
            return
        import pandas as pd
        df = pd.DataFrame(self.log_data)
        summary = {
            'vram_used_mean': float(df['vram_used_gb'].mean()),
            'vram_used_max': float(df['vram_used_gb'].max()),
            'vram_used_min': float(df['vram_used_gb'].min()),
            'vram_peak_max': float(df['vram_peak_gb'].max()),
            'vram_free_mean': float(df['vram_free_gb'].mean()),
        }
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
