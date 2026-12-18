# utils/model.py
"""EdgeVMamba: compact Vision State Space model for skin-lesion classification.

Structure (VMamba-style, edge-sized):
    patch_embed (Conv k=s=patch) -> +pos_embed -> n x VSSBlock -> LN -> GAP -> head
VSSBlock = pre-norm residual with a bidirectional Mamba (forward + reverse
scan, a simplified SS2D) followed by an MLP.
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from utils.mamba import MambaBlock


class BiMambaBlock(nn.Module):
    """Bidirectional Mamba: forward scan + reversed scan, summed (simplified SS2D)."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.fwd = MambaBlock(d_model, d_state, d_conv, expand)
        self.bwd = MambaBlock(d_model, d_state, d_conv, expand)

    def forward(self, x):
        y_fwd = self.fwd(x)
        y_bwd = self.bwd(torch.flip(x, dims=[1]))
        return y_fwd + torch.flip(y_bwd, dims=[1])


class Mlp(nn.Module):
    def __init__(self, d_model, hidden, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class VSSBlock(nn.Module):
    """Vision State Space block: x + BiMamba(LN(x)); x + MLP(LN(x))."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 mlp_ratio=2.0, dropout=0.0, drop_path=0.0,
                 use_checkpointing=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mamba = BiMambaBlock(d_model, d_state, d_conv, expand)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = Mlp(d_model, int(d_model * mlp_ratio), dropout)
        self.drop_path = drop_path
        self.use_checkpointing = use_checkpointing

    def _drop_path(self, x):
        if self.training and self.drop_path > 0.0 and torch.rand(1).item() < self.drop_path:
            return torch.zeros_like(x)
        return x

    def _forward(self, x):
        x = x + self._drop_path(self.mamba(self.norm1(x)))
        x = x + self._drop_path(self.mlp(self.norm2(x)))
        return x

    def forward(self, x):
        if self.use_checkpointing and self.training and x.requires_grad:
            return grad_checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class EdgeVMamba(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=7,
                 d_model=192, n_layers=4, d_state=16, d_conv=4, expand=2,
                 mlp_ratio=2.0, dropout=0.1, drop_path=0.1,
                 use_checkpointing=False):
        super().__init__()
        assert img_size % patch_size == 0, \
            f"img_size {img_size} must be divisible by patch_size {patch_size}"
        self.patch_embed = nn.Conv2d(in_chans, d_model,
                                     kernel_size=patch_size, stride=patch_size)
        n_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.layers = nn.ModuleList([
            VSSBlock(d_model, d_state, d_conv, expand, mlp_ratio,
                     dropout=dropout,
                     drop_path=drop_path * i / max(1, n_layers - 1),
                     use_checkpointing=use_checkpointing)
            for i in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (b, l, d)
        x = x + self.pos_embed
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.head(x.mean(dim=1))

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config):
    """Build EdgeVMamba from parsed config.yaml dict."""
    m = config['model']
    d = config['dataset']
    t = config.get('training', {})
    return EdgeVMamba(
        img_size=d['img_size'],
        patch_size=m.get('patch_size', 16),
        in_chans=m.get('in_chans', 3),
        num_classes=d['num_classes'],
        d_model=m.get('d_model', 192),
        n_layers=m.get('n_layers', 4),
        d_state=m.get('d_state', 16),
        d_conv=m.get('d_conv', 4),
        expand=m.get('expand', 2),
        mlp_ratio=m.get('mlp_ratio', 2.0),
        dropout=m.get('dropout', 0.1),
        drop_path=m.get('drop_path', 0.1),
        use_checkpointing=t.get('gradient_checkpointing', False),
    )


BASELINE_KEYS = ('mobilenetv3_small', 'resnet18', 'efficientnet_lite0')


def _replace_head(model, num_classes):
    """Swap the classification head for a new num_classes output layer."""
    if hasattr(model, 'classifier'):  # mobilenet / efficientnet
        import torch.nn as nn
        old = model.classifier
        if hasattr(old, '__len__'):  # Sequential: replace last Linear
            in_f = old[-1].in_features
            old[-1] = nn.Linear(in_f, num_classes)
        else:
            in_f = getattr(old, 'in_features', None)
            model.classifier = nn.Linear(in_f, num_classes) if in_f \
                else nn.Identity()
    elif hasattr(model, 'fc'):  # resnet
        import torch.nn as nn
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_baseline(model_key: str, num_classes: int, pretrained: bool = True):
    """Efficient-CNN baselines (torchvision, ImageNet-pretrained optional).

    These anchor RQ1 of the research design: SSM vs efficient CNN under an
    identical leakage-free protocol on the same edge GPU.
    """
    import torchvision.models as tvm

    if model_key == 'mobilenetv3_small':
        weights = tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.mobilenet_v3_small(weights=weights)
        return _replace_head(model, num_classes)
    if model_key == 'resnet18':
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.resnet18(weights=weights)
        return _replace_head(model, num_classes)
    if model_key == 'efficientnet_lite0':
        # torchvision has no lite0; B0 is the closest efficient variant shipped
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.efficientnet_b0(weights=weights)
        return _replace_head(model, num_classes)
    raise ValueError(f"unknown baseline: {model_key} "
                     f"(available: {BASELINE_KEYS})")


def build_any(config, model_key=None, pretrained=None):
    """Unified builder: EdgeVMamba or a CNN baseline by key."""
    key = model_key or config.get('model', {}).get('key', 'edgemamba')
    if key == 'edgemamba':
        return build_model(config), 'edgemamba'
    if key in BASELINE_KEYS:
        if pretrained is None:
            pretrained = True  # baselines default to ImageNet init
        return build_baseline(key, config['dataset']['num_classes'], pretrained), key
    raise ValueError(f"unknown model key: {key}")

