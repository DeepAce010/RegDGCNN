"""Steady 2D incompressible Euler residuals.

Viscous and turbulent terms are left out, so residuals are only taken at
nodes further than sdf_min from the wall.
"""
import torch


def predict_with_gradients(model, graph, stats):
    """Fields [ux, uy, p] and their x and y derivatives, all in physical units.

    Moving a node also changes its wall distance, so sdf_grad enters the
    direction. All nodes move together over a fixed airfoil.
    """
    x = graph["x"]
    directions = x.new_zeros(2, *x.shape)
    for axis in (0, 1):
        directions[axis, :, axis] = 1.0
        directions[axis, :, 4] = graph["sdf_grad"][:, axis]
    pred, grad = model.with_tangent(x, directions / stats["x_std"], graph["neighbours"])
    return pred, pred * stats["y_std"] + stats["y_mean"], grad * stats["y_std"]


def euler_residuals(fields, grad, inlet_speed, mask):
    """Mean squared residuals, made dimensionless with inlet speed and chord (1 m).

    Pressure is kinematic (p / rho), as stored in AirfRANS.
    """
    u, v = fields[:, 0], fields[:, 1]
    (u_x, v_x, p_x), (u_y, v_y, p_y) = grad[0].T, grad[1].T
    continuity = (u_x + v_y) / inlet_speed
    momentum_x = (u * u_x + v * u_y + p_x) / inlet_speed**2
    momentum_y = (u * v_x + v * v_y + p_y) / inlet_speed**2
    return torch.stack([(r[mask] ** 2).mean() for r in (continuity, momentum_x, momentum_y)])


def physics_loss(model, graph, stats, sdf_min=0.02):
    """Return the normalised prediction and the three residuals."""
    pred, fields, grad = predict_with_gradients(model, graph, stats)
    x_phys = graph["x"] * stats["x_std"] + stats["x_mean"]
    speed = x_phys[0, 2:4].norm()
    return pred, euler_residuals(fields, grad, speed, x_phys[:, 4] > sdf_min)
