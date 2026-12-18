# scripts/13b_bench_rev.py
"""Inference latency benchmark of the revised checkpoints (Table 8).

Measures the seed-42 lesion-aware checkpoint of the seven configurations on the machine where
this script runs (the laptop; the training itself ran on the campus PC). Protocol (that of
scripts/13_bench.py, with more repeats):
  GPU, fp32, tensors preloaded on device, per-iteration CUDA synchronization, host-to-device
  transfer and preprocessing excluded: 10 repeats x (30 warm-up + 150 measured) = 1,500 iterations
  for batches 1 and 4
  CPU: batch 1, 10 repeats x (10 warm-up + 100 measured) = 1,000 iterations
  The laptop is shared with desktop applications, so latency drifts from minute to minute (17 Dec
  2026: up to 2x between sessions for Edge-VMamba on the CPU). The many repeats make the reported
  SD cover that drift; the process runs at above-normal priority unless --normal-priority is given.
Output: results/bench_rev.json, read by scripts/36_build_mji_revised.py (Table 8).

The checkpoints come from the results zip of the PC (models/<run name>/best.pth); the run
records results/leak_v2/runs/<config>_s42_clean.json name them.

Usage (from the project root)
  python scripts/13b_bench_rev.py                 all seven configurations
  python scripts/13b_bench_rev.py --quick         1 repeat x (5 + 20) iterations: mechanics test only
  python scripts/13b_bench_rev.py --configs edge resnet_tl
"""
import argparse
import ctypes
import json
import pickletools
import platform
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.model import build_any  # noqa: E402

ORDER = ['edge', 'mnv3_scratch', 'resnet_scratch', 'effnet_scratch', 'mnv3_tl', 'resnet_tl', 'effnet_tl']
DEFAULT_OUT = ROOT / 'results' / 'bench_rev.json'
QUICK_OUT = ROOT / 'results' / 'bench_rev_quick_test.json'
ALLOWED_PICKLE_ROOTS = {'torch', 'numpy', 'collections', 'builtins', '_codecs'}


def pickle_globals_of(path):
    """global names the pickles inside a torch checkpoint refer to; reads opcodes only"""
    found, run = set(), []
    with zipfile.ZipFile(path) as z:
        for m in z.namelist():
            if m.endswith('.pkl'):
                for op, arg, _ in pickletools.genops(z.read(m)):
                    if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'):
                        run.append(arg)
                        continue
                    if op.name == 'STACK_GLOBAL' and len(run) >= 2:
                        found.add('.'.join(run[:-1]) + ' ' + run[-1])
                    elif op.name == 'GLOBAL':
                        found.add(arg)
                    run = []
    return found


def load_checkpoint(path):
    """the checkpoints were written on another machine: load tensors only, or nothing"""
    try:
        with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype]):
            return torch.load(str(path), map_location='cpu', weights_only=True), 'weights_only=True'
    except Exception:  # noqa: BLE001
        pass
    roots = {g.partition(' ')[0].split('.')[0] for g in pickle_globals_of(path)}
    if not roots <= ALLOWED_PICKLE_ROOTS:
        raise SystemExit(f'{path.name}: its pickles refer to {sorted(roots)}; it is not loaded.')
    return torch.load(str(path), map_location='cpu', weights_only=False), 'pickles scanned against a whitelist'


def timed(fn, warmup, measured, sync=True):
    sync = sync and torch.cuda.is_available()      # CPU timings must not wait for the GPU
    for _ in range(warmup):
        fn()
    if sync:
        torch.cuda.synchronize()
    times = []
    for _ in range(measured):
        t0 = time.perf_counter()
        fn()
        if sync:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def summarize(times):
    times = sorted(times)
    return {'mean_ms': round(sum(times) / len(times), 3),
            'median_ms': round(statistics.median(times), 3),
            'sd_ms': round(statistics.stdev(times), 3) if len(times) > 1 else 0.0,
            'p95_ms': round(times[int(0.95 * len(times)) - 1], 3),
            'n_iters': len(times)}


def environment():
    info = {'python': sys.version.split()[0], 'platform': platform.platform(), 'processor': platform.processor(),
            'torch': torch.__version__, 'cpu_threads': torch.get_num_threads(), 'cuda_available': torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({'gpu': p.name, 'gpu_total_mem_gb': round(p.total_memory / 1024 ** 3, 2), 'cuda_runtime': torch.version.cuda})
        try:
            q = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,name,utilization.gpu', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=20)
            info['nvidia_smi'] = q.stdout.strip().splitlines()[:1]
        except Exception:  # noqa: BLE001
            info['nvidia_smi'] = None
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='*', default=None)
    ap.add_argument('--records', default=str(ROOT / 'results' / 'leak_v2' / 'runs'), help='directory of the run records')
    ap.add_argument('--out', default=None, help='default results/bench_rev.json, or results/bench_rev_quick_test.json with --quick')
    ap.add_argument('--quick', action='store_true', help='1 repeat x (5 warm-up + 20 measured): mechanics test only, never a Table 8 result')
    ap.add_argument('--normal-priority', action='store_true', help='do not raise the process priority (default: above normal)')
    a = ap.parse_args()
    a.out = a.out or str(QUICK_OUT if a.quick else DEFAULT_OUT)
    if a.quick and Path(a.out).resolve() == DEFAULT_OUT.resolve():
        raise SystemExit('a quick test is not a Table 8 result: use another --out (default results/bench_rev_quick_test.json).')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available: Table 8 needs the GPU latency on this machine.')
    device = torch.device('cuda')
    reps, warm, meas = (1, 5, 20) if a.quick else (10, 30, 150)
    creps, cwarm, cmeas = (1, 3, 10) if a.quick else (10, 10, 100)
    high = False
    if not a.normal_priority and sys.platform == 'win32':
        k32 = ctypes.windll.kernel32                      # explicit types: the pseudo-handle must be passed as a pointer
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass.restype = ctypes.c_int
        high = bool(k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00008000))   # ABOVE_NORMAL_PRIORITY_CLASS
    print('priority above normal:', high, flush=True)
    results = {'protocol': {'device': 'fp32, tensors preloaded on device, per-iteration CUDA-synchronized, '
                                      'excludes host-to-device copy and preprocessing',
                            'gpu': f'{reps} repeats x ({warm} warm-up + {meas} measured) for batches 1 and 4',
                            'cpu': f'batch 1, {creps} repeats x ({cwarm} warm-up + {cmeas} measured)',
                            'quick_test': bool(a.quick), 'above_normal_priority': bool(high)},
               'environment': environment()}
    print('environment:', json.dumps(results['environment']))
    models_dir = ROOT.joinpath('models').resolve()
    plan = []                                   # everything must be in place before anything is measured
    for c in (a.configs or ORDER):
        rec_path = Path(a.records) / f'{c}_s42_clean.json'
        if not rec_path.exists():
            raise SystemExit(f'{c}: no run record {rec_path.name}; Table 8 needs all seven configurations.')
        rec = json.load(open(rec_path, encoding='utf-8'))
        ck = ROOT.joinpath(*rec['checkpoint'].replace(chr(92), '/').split('/')).resolve()
        if not ck.exists() or models_dir not in ck.parents:
            raise SystemExit(f'{c}: checkpoint {ck} is missing or not inside models/; nothing was measured.')
        plan.append((c, rec, ck))
    for c, rec, ck in plan:
        ckpt, how = load_checkpoint(ck)
        print(f'[load] {c}: {how}', flush=True)
        model, _ = build_any(ckpt['config'], ckpt.get('model_key', rec.get('model_key')),
                             pretrained=(rec.get('model_key') == 'edgemamba'))
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device).eval()
        r = {'checkpoint': ck.relative_to(ROOT).as_posix(), 'run_name': rec['run_name'], 'params_M': rec['params_M']}
        with torch.no_grad():
            x1 = torch.randn(1, 3, 224, 224, device=device)
            x4 = torch.randn(4, 3, 224, 224, device=device)
            b1, b4 = [], []
            for _ in range(reps):
                b1 += timed(lambda: model(x1), warm, meas)
                b4 += timed(lambda: model(x4), warm, meas)
            r['gpu_b1'] = summarize(b1)
            r['gpu_b4'] = summarize(b4)
            r['b1'] = r['gpu_b1']['mean_ms']
            r['b1_sd'] = r['gpu_b1']['sd_ms']
            r['thr_b4'] = round(4 / (r['gpu_b4']['mean_ms'] / 1000.0), 2)
            cpu = model.to('cpu')
            xc = torch.randn(1, 3, 224, 224)
            ct = []
            for _ in range(creps):
                ct += timed(lambda: cpu(xc), cwarm, cmeas, sync=False)
            r['cpu_b1_detail'] = summarize(ct)
            r['cpu_b1'] = round(r['cpu_b1_detail']['mean_ms'], 1)
            model.to(device)
        results[c] = r
        print(f"[done] {c}: b1 {r['b1']} +- {r['b1_sd']} ms | b4 {r['thr_b4']} img/s | cpu_b1 {r['cpu_b1']} ms", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    results['complete'] = all(c in results for c in ORDER)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.out).with_suffix('.tmp')         # the builder reads results/bench_rev.json: never a half-written file
    with open(tmp, 'w') as f:
        json.dump(results, f, indent=2)
    tmp.replace(a.out)
    print(f'saved: {a.out}')
    if a.quick:
        print('QUICK TEST ONLY: these numbers are not for the manuscript')


if __name__ == '__main__':
    main()
