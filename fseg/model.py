"""3D U-Net for seismic fault segmentation.

Same layout as the simplified U-Net in Wu et al. (2019) FaultSeg3D:
3 pooling levels, 16-32-64-128 features, two 3x3x3 convs per level,
nearest-neighbour upsampling with skip connections, 1x1x1 output conv.
The network returns logits; apply a sigmoid to get fault probability.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout, norm=False):
    layers = []
    for c in (cin, cout):
        layers.append(nn.Conv3d(c, cout, 3, padding=1))
        if norm:  # not in the original network; speeds up convergence a lot
            layers.append(nn.GroupNorm(4, cout))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class FaultUNet(nn.Module):
    def __init__(self, base=16, norm=False, mid=None):
        super().__init__()
        b = base
        m = mid or 8 * b  # the original (2019) faultSeg weights use a 512-wide middle
        self.enc1 = _block(1, b, norm)
        self.enc2 = _block(b, 2 * b, norm)
        self.enc3 = _block(2 * b, 4 * b, norm)
        self.mid = _block(4 * b, m, norm)
        self.dec3 = _block(m + 4 * b, 4 * b, norm)
        self.dec2 = _block(4 * b + 2 * b, 2 * b, norm)
        self.dec1 = _block(2 * b + b, b, norm)
        self.out = nn.Conv3d(b, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool3d(e1, 2))
        e3 = self.enc3(F.max_pool3d(e2, 2))
        m = self.mid(F.max_pool3d(e3, 2))
        d3 = self.dec3(torch.cat([F.interpolate(m, scale_factor=2.0), e3], 1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2.0), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2.0), e1], 1))
        return self.out(d1)


def load_model(path):
    """Build the network matching a saved state dict (with or without GroupNorm)."""
    sd = torch.load(path)
    sd = sd.get("model", sd)
    mid = sd["mid.0.weight"].shape[0]
    net = FaultUNet(norm="enc1.1.weight" in sd, mid=mid)
    net.load_state_dict(sd)
    if mid == 512:  # original 2018 faultSeg weights: different input convention
        net = WuOriginal(net)
    return net.eval()


class WuOriginal(nn.Module):
    """Wraps the original faultSeg weights so they accept the same input as the
    other models here (z-scored, axes depth/y/x). That network was trained on
    amplitudes scaled to 0-255 with the vertical axis last; checked against the
    authors' shipped validation predictions (identical output)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        x = (x.clamp(-5, 5) + 5) * 25.5
        return self.net(x.permute(0, 1, 4, 3, 2)).permute(0, 1, 4, 3, 2)
