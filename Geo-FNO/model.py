"""Geo-FNO on the AirfRANS C-grid.

The mesh around the airfoil unrolls into a rectangle: one axis follows the
wake and the surface, the other leaves the wall. A Fourier neural operator
works on that rectangle.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.flow import FEATURES
from src.flow_data import grid_residual, inputs
from src.prepare import PARTS

SCALE = (0.3, 0.15, 0.1)  # rough size of the correction to u, v and p


class SpectralConv(nn.Module):
    """Mix channels separately for each of the lowest Fourier modes."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(2, width, width, *modes, 2) / width)

    def forward(self, h):
        m1, m2 = self.modes
        f = torch.fft.rfft2(h.float(), norm="ortho")
        out = torch.zeros_like(f)
        w = torch.view_as_complex(self.weight)
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", f[:, :, :m1, :m2], w[0])
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", f[:, :, -m1:, :m2], w[1])
        return torch.fft.irfft2(out, s=h.shape[-2:], norm="ortho")


class GeoFNO(nn.Module):
    kind = "geofno"

    def __init__(self, grid=(128, 64), width=32, modes=(24, 16), layers=5, condition=66):
        super().__init__()
        self.grid, self.pad = grid, 8
        self.shape = nn.Sequential(nn.Linear(condition, 128), nn.SiLU(), nn.Linear(128, 64))
        self.first = nn.Conv2d(FEATURES + 64 + 2, width, 1)
        self.spectral = nn.ModuleList(SpectralConv(width, modes) for _ in range(layers))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.mix = nn.ModuleList(nn.Sequential(nn.Conv2d(width, width, 1), nn.SiLU(), nn.Conv2d(width, width, 1))
                                 for _ in range(layers))
        self.last = nn.Sequential(nn.Conv2d(width, 128, 1), nn.SiLU(), nn.Conv2d(128, 3, 1))
        self.register_buffer("scale", torch.tensor(SCALE))
        number = torch.arange(grid[0] * grid[1]).view(grid)
        a, b = round(PARTS[1] * grid[0]), round(PARTS[3] * grid[0])
        self.field_nodes, self.wall_nodes = slice(None), number[a:b, 0]

    def forward(self, x, condition, grid=None):
        n1, n2 = grid or self.grid
        b = len(x)
        x = x.transpose(1, 2).reshape(b, -1, n1, n2)
        place = torch.stack(torch.meshgrid(torch.linspace(0, 1, n1, device=x.device),
                                           torch.linspace(0, 1, n2, device=x.device), indexing="ij"))
        code = self.shape(condition)[:, :, None, None].expand(-1, -1, n1, n2)
        h = self.first(torch.cat([x, code, place.expand(b, -1, -1, -1)], dim=1))
        h = F.pad(h, (0, self.pad, 0, self.pad), mode="replicate")
        for spectral, local, mix in zip(self.spectral, self.local, self.mix):
            h = h + mix(F.silu(spectral(h) + local(h)))
        h = self.last(h[..., :n1, :n2])
        return h.reshape(b, 3, -1).transpose(1, 2) * self.scale

    def sample(self, case, jitter=False, grid=None):
        """Mesh nodes on the rectangle. Jitter shifts the inner lines, so training sees other nodes each time."""
        n1, n2 = grid or self.grid
        device, marks = case["xy"].device, case["marks"].float()
        a = torch.linspace(0, 1, n1, device=device)
        b = torch.linspace(0, 1, n2, device=device)
        if jitter:
            a = (a + (torch.rand_like(a) - 0.5) / (n1 - 1)).clamp(0, 1)
            b[1:-1] += (torch.rand(n2 - 2, device=device) - 0.5) / (n2 - 1)
        parts = a.new_tensor(PARTS)
        k = (torch.searchsorted(parts, a, right=True) - 1).clamp(0, len(PARTS) - 2)
        i = (marks[k] + (a - parts[k]) / (parts[k + 1] - parts[k]) * (marks[k + 1] - marks[k])).round().long()
        j = (b[None] * case["end"][i][:, None]).round().long()
        return case["table"][i[:, None], j].reshape(-1).long()

    def physics(self, batch, idx, pred, condition):
        """Euler residuals of the predicted rectangle."""
        shape = (len(batch), *self.grid)
        xy, sdf = (torch.stack([c[key][i] for c, i in zip(batch, idx)]) for key in ("xy", "sdf"))
        return grid_residual(xy.reshape(*shape, 2), pred.reshape(*shape, 3), sdf.reshape(shape)).sum()

    def predict(self, case, grid=None):
        """Predict on the rectangle, then interpolate the correction to every mesh node."""
        n1, n2 = grid or self.grid
        x, _ = inputs(case, self.sample(case, grid=(n1, n2)))
        correction = self(x[None], case["condition"][None], (n1, n2)).transpose(1, 2).reshape(1, 3, n1, n2)
        place = case["ab"].flip(-1)[None, None] * 2 - 1
        correction = F.grid_sample(correction, place, align_corners=True, padding_mode="border")[0, :, 0].T
        prior = torch.cat([inputs(case, idx)[1] for idx in
                           torch.arange(len(case["xy"]), device=x.device).split(32768)])
        return prior + correction
