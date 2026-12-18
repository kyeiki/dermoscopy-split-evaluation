# scripts/01_setup.py
"""Environment verification: packages, CUDA, GPU, Mamba block forward/backward."""
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPORT_PATH = ROOT / "logs" / "setup_report.json"


def main():
    report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'python': sys.version,
        'platform': platform.platform(),
        'checks': {},
        'all_ok': False,
    }
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            result = fn()
            report['checks'][name] = {'ok': True, 'detail': result}
            print(f"[OK] {name}: {result}")
        except Exception as e:
            ok = False
            report['checks'][name] = {'ok': False, 'error': str(e)}
            print(f"[FAIL] {name}: {e}")

    def import_torch():
        import torch
        return torch.__version__

    def check_cuda():
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        p = torch.cuda.get_device_properties(0)
        return f"{p.name}, {p.total_memory/1024**3:.2f} GB, cc{p.major}{p.minor}"

    def check_matmul():
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA")
        x = torch.randn(512, 512, device='cuda')
        y = x @ x
        torch.cuda.synchronize()
        return f"512x512 matmul ok, mean={y.mean().item():.4f}"

    def check_numpy():
        import numpy
        return numpy.__version__

    def check_cv2():
        import cv2
        return cv2.__version__

    def check_albu():
        import albumentations
        return albumentations.__version__

    def check_sklearn():
        import sklearn
        return sklearn.__version__

    def check_pynvml():
        from utils.vram_monitor import get_vram_usage
        s = get_vram_usage()
        return f"source={s['source']}, total={s['total']:.2f}GB"

    def check_mamba_forward():
        import torch
        from utils.mamba import MambaBlock
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        block = MambaBlock(d_model=64, d_state=16, d_conv=4, expand=2).to(device)
        x = torch.randn(2, 49, 64, device=device, requires_grad=True)
        y = block(x)
        y.sum().backward()
        assert y.shape == (2, 49, 64) and x.grad is not None
        return f"forward+backward ok on {device}, out={tuple(y.shape)}"

    def check_model_forward():
        import torch
        from utils.model import EdgeVMamba
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = EdgeVMamba(img_size=224, patch_size=16, num_classes=7,
                           d_model=96, n_layers=2).to(device)
        x = torch.randn(2, 3, 224, 224, device=device)
        with torch.no_grad():
            y = model(x)
        n_params = model.count_parameters()
        assert y.shape == (2, 7)
        return f"EdgeVMamba ok on {device}, params={n_params/1e6:.2f}M"

    def check_amp():
        import torch
        if not torch.cuda.is_available():
            return "skipped (no cuda)"
        scaler = torch.cuda.amp.GradScaler()
        return "GradScaler ok"

    check('torch', import_torch)
    check('cuda', check_cuda)
    check('gpu_matmul', check_matmul)
    check('numpy', check_numpy)
    check('opencv', check_cv2)
    check('albumentations', check_albu)
    check('sklearn', check_sklearn)
    check('vram_monitor', check_pynvml)
    check('mamba_block', check_mamba_forward)
    check('edgemamba_model', check_model_forward)
    check('amp', check_amp)

    report['all_ok'] = ok
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, 'w') as f:
        json.dump(report, f, indent=2)
    print("\n" + "=" * 60)
    print(f"ALL CHECKS PASSED: {ok}")
    print(f"report: {REPORT_PATH}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
