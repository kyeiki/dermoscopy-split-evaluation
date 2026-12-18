# utils/pruning.py
"""Dynamic Activation Pruning (DAP) for Mamba/VSS blocks.

Masks the lowest-magnitude channels of each target block's output during
training. Includes:
  - adaptive ratio ramp-up (initial -> target over `rampup_epochs`)
  - Straight-Through Estimator (STE) so gradients flow through the mask
  - per-layer statistics for analysis

STE note: the correct STE identity is
    y = x * mask + (x * (1 - mask) - (x * (1 - mask)).detach())
which has forward value x*mask and identity gradient w.r.t. x.
"""
import json
from typing import Any, Dict, List

import torch
import torch.nn as nn


class DynamicActivationPruner:
    def __init__(self, model: nn.Module, initial_ratio: float = 0.1,
                 target_ratio: float = 0.3, rampup_epochs: int = 5,
                 use_ste: bool = True, hook_targets: List[str] = None):
        self.model = model
        self.initial_ratio = initial_ratio
        self.target_ratio = target_ratio
        self.rampup_epochs = rampup_epochs
        self.use_ste = use_ste
        # Default targets the Mamba blocks themselves (class MambaBlock).
        # You can widen this, e.g. ["VSS", "SS2D", "Mamba"], but then
        # container blocks (e.g. BiMambaBlock) get hooked too.
        self.hook_targets = hook_targets or ['MambaBlock']

        self.current_epoch = 0
        self.pruning_ratio = initial_ratio
        self.hooks: List = []
        self.hooked_modules: List[str] = []
        # force_active: run pruning even in eval mode (used by A/B measurement)
        self.force_active = False
        self.pruned_stats = {
            'total_activations': 0,
            'pruned_activations': 0,
            'per_layer_stats': {},
        }

    def set_epoch(self, epoch: int):
        """Adaptive pruning ratio per epoch (linear ramp-up)."""
        self.current_epoch = epoch
        if epoch < self.rampup_epochs:
            self.pruning_ratio = self.initial_ratio + \
                (self.target_ratio - self.initial_ratio) * (epoch / max(1, self.rampup_epochs))
        else:
            self.pruning_ratio = self.target_ratio

    def _activation_pruning_hook(self, module, input, output):
        if not (module.training or self.force_active):
            return output
        if not torch.is_tensor(output) or output.dim() != 3:
            return output  # expect (batch, seq, dim)

        module_name = module.__class__.__name__

        with torch.no_grad():
            magnitude = output.detach().abs().mean(dim=(0, 1))  # (dim,)
            threshold = torch.quantile(magnitude.float(), self.pruning_ratio)
            mask = (magnitude >= threshold).float()

            total = int(magnitude.numel())
            pruned = int((magnitude < threshold).sum().item())

            layer_stats = self.pruned_stats['per_layer_stats'].setdefault(
                module_name, {'total': 0, 'pruned': 0, 'count': 0})
            layer_stats['total'] += total
            layer_stats['pruned'] += pruned
            layer_stats['count'] += 1
            self.pruned_stats['total_activations'] += total
            self.pruned_stats['pruned_activations'] += pruned

        m = mask.view(1, 1, -1)
        if self.use_ste:
            residual = output * (1 - m)
            pruned_output = output * m + (residual - residual.detach())
        else:
            pruned_output = output * m
        return pruned_output

    def attach_hooks(self):
        """Attach hooks. Matching is EXACT class-name equality: substring
        matching double-prunes (e.g. 'MambaBlock' matching 'BiMambaBlock'),
        compounding ratios across nested blocks."""
        self.hooks = []
        self.hooked_modules = []
        for name, module in self.model.named_modules():
            if module.__class__.__name__ in self.hook_targets:
                hook = module.register_forward_hook(self._activation_pruning_hook)
                self.hooks.append(hook)
                self.hooked_modules.append(name)
        print(f"[pruner] attached {len(self.hooks)} hooks "
              f"(exact targets={self.hook_targets}, ratio={self.pruning_ratio:.3f})")
        for name in self.hooked_modules:
            print(f"[pruner]   hook -> {name}")

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.hooked_modules = []

    def get_stats(self) -> Dict[str, Any]:
        total = self.pruned_stats['total_activations']
        pruned = self.pruned_stats['pruned_activations']
        return {
            'target_ratio': self.pruning_ratio,
            'actual_ratio': pruned / max(1, total),
            'total_activations': total,
            'pruned_activations': pruned,
            'per_layer_stats': {
                name: {
                    'avg_ratio': s['pruned'] / max(1, s['total']),
                    'total': s['total'],
                    'pruned': s['pruned'],
                    'calls': s['count'],
                }
                for name, s in self.pruned_stats['per_layer_stats'].items()
            },
        }

    def reset_stats(self):
        self.pruned_stats = {
            'total_activations': 0,
            'pruned_activations': 0,
            'per_layer_stats': {},
        }

    def save_stats(self, filepath):
        with open(filepath, 'w') as f:
            json.dump(self.get_stats(), f, indent=2)


@torch.no_grad()
def measure_vram_savings(model, device, sample_input, pruner: DynamicActivationPruner):
    """Inference-mode A/B peak-memory comparison (no autograd graph, eval mode
    on both sides; pruning forced via force_active so no dropout interferes)."""
    was_ratio = pruner.pruning_ratio
    pruner.pruning_ratio = pruner.target_ratio
    model.eval()

    def _measure(force):
        pruner.force_active = force
        torch.cuda.reset_peak_memory_stats()  # reset BEFORE forward, else the
        # reading is contaminated by the previous pass / training-era peak
        _ = model(sample_input.to(device))
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 1024**3

    vram_without = _measure(False)
    vram_with = _measure(True)
    pruner.force_active = False
    pruner.pruning_ratio = was_ratio
    return {
        'vram_without_pruning_gb': vram_without,
        'vram_with_pruning_gb': vram_with,
        'savings_gb': max(0.0, vram_without - vram_with),
        'mode': 'inference_no_grad',
    }
