"""RegDGCNN (four EdgeConv blocks, one skip connection) and a pointwise MLP baseline.

EdgeConv is written out for a fixed number of neighbours. It matches
torch_geometric.nn.EdgeConv with max aggregation.

The networks use LayerNorm. Each training step sees one simulation, and
BatchNorm would remove the inlet velocity, which is constant within it.
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def mlp_with_tangent(layers, h, dh):
    """Apply an MLP to h and carry the derivatives dh through the same layers."""
    for layer in layers:
        if isinstance(layer, nn.Linear):
            h, dh = layer(h), dh @ layer.weight.T
        elif isinstance(layer, nn.LayerNorm):
            centred = h - h.mean(-1, keepdim=True)
            d_centred = dh - dh.mean(-1, keepdim=True)
            std = (centred.pow(2).mean(-1, keepdim=True) + layer.eps).sqrt()
            d_std = (centred * d_centred).mean(-1, keepdim=True) / std
            dh = (d_centred - centred / std * d_std) / std * layer.weight
            h = centred / std * layer.weight + layer.bias
        elif isinstance(layer, nn.ReLU):
            active = h > 0
            h, dh = h * active, dh * active
        else:
            raise TypeError(type(layer))
    return h, dh


def edge_features(h, neighbours):
    """[h_i, h_j - h_i] for every node i and neighbour j."""
    centre = h.unsqueeze(-2).expand(*h.shape[:-1], neighbours.shape[1], h.shape[-1])
    return torch.cat([centre, h[..., neighbours, :] - centre], dim=-1)


class EdgeConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(),
        )

    def forward(self, h, neighbours):
        return self.mlp(edge_features(h, neighbours)).amax(dim=1)

    def with_tangent(self, h, dh, neighbours):
        m, dm = mlp_with_tangent(
            self.mlp, edge_features(h, neighbours), edge_features(dh, neighbours)
        )
        h, winner = m.max(dim=1)
        index = winner[None, :, None, :].expand(len(dm), -1, -1, -1)
        return h, dm.gather(2, index).squeeze(2)


class RegDGCNN(nn.Module):
    """Maps [x, y, inlet_ux, inlet_uy, sdf] to [ux, uy, p] at every node."""

    def __init__(self, in_channels=5, hidden=256, out_channels=3):
        super().__init__()
        self.ec1 = EdgeConvBlock(in_channels, hidden)
        self.ec2 = EdgeConvBlock(hidden, hidden)
        self.ec3 = EdgeConvBlock(hidden, hidden)
        self.ec4 = EdgeConvBlock(hidden, hidden)
        self.decoder = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_channels),
        )

    def forward(self, x, neighbours):
        h1 = self.ec1(x, neighbours)
        h2 = self.ec2(h1, neighbours)
        h3 = self.ec3(h2, neighbours)
        h4 = self.ec4(h3, neighbours) + h2
        return self.decoder(h4)

    def with_tangent(self, x, dx, neighbours):
        """Prediction and its derivatives along the directions dx, shape (D, N, 5).

        Blocks are recomputed in the backward pass, which keeps memory low.
        """
        def run(block, h, dh):
            return checkpoint(block.with_tangent, h, dh, neighbours, use_reentrant=False)

        h1, d1 = run(self.ec1, x, dx)
        h2, d2 = run(self.ec2, h1, d1)
        h3, d3 = run(self.ec3, h2, d2)
        h4, d4 = run(self.ec4, h3, d3)
        return mlp_with_tangent(self.decoder, h4 + h2, d4 + d2)


class MLP(nn.Module):
    """Baseline without neighbours. Each node is predicted on its own."""

    def __init__(self, in_channels=5, hidden=256, out_channels=3, depth=8):
        super().__init__()
        layers = [nn.Linear(in_channels, hidden), nn.LayerNorm(hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Linear(hidden, out_channels))

    def forward(self, x, neighbours=None):
        return self.net(x)

    def with_tangent(self, x, dx, neighbours=None):
        return mlp_with_tangent(self.net, x, dx)


MODELS = {"regdgcnn": RegDGCNN, "mlp": MLP}
