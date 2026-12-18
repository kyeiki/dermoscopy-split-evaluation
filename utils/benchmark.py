# utils/benchmark.py
"""Hook-based parameter & MACs/FLOPs counter (CPU, architecture-only).

Counts Conv1d/Conv2d/Linear MACs via forward hooks with 1-sample input.
NOTE: excludes SSM scan einsums, LayerNorm, softmax etc. (kernel-dependent);
for Mamba blocks only the proj/conv layers are counted. Report as
'proj-conv-linear MACs' in the paper, not total op count.
"""
import torch
import torch.nn as nn


@torch.no_grad()
def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model, img_size=224, in_chans=3) -> dict:
    """Return {'params': int, 'macs': int, 'gflops_approx': float}."""
    macs = [0]
    handles = []

    def conv_hook(module, inp, out):
        # out: (b, c_out, *spatial)
        out_elems = out.numel() // (out.shape[0] or 1)
        k = module.kernel_size[0] if isinstance(module.kernel_size, tuple) \
            else module.kernel_size
        if isinstance(module, nn.Conv2d):
            k = module.kernel_size[0] * module.kernel_size[1]
        macs[0] += out_elems * (k * module.in_channels // module.groups)

    def linear_hook(module, inp, out):
        out_elems = out.numel() // (out.shape[0] or 1)
        macs[0] += out_elems * module.in_features

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    x = torch.zeros(1, in_chans, img_size, img_size, device=device)
    with torch.no_grad():
        _ = model(x)
    for h in handles:
        h.remove()
    if was_training:
        model.train()
    return {
        'params': count_params(model),
        'macs': macs[0],
        'gflops_approx': round(2.0 * macs[0] / 1e9, 4),  # 1 MAC ~ 2 FLOPs
        'note': 'Conv1d/Conv2d/Linear MACs only; SSM scan ops excluded',
    }
