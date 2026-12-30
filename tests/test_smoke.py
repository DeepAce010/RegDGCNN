"""Quick checks on synthetic data. No dataset or GPU needed."""
import json

import numpy as np
import pytest
import torch

from src.data import case_names, fit_stats, fixed_graphs, nearest_neighbours
from src.model import MLP, RegDGCNN
from src.physics import euler_residuals, physics_loss, predict_with_gradients


def small_setup(model_class=RegDGCNN):
    torch.manual_seed(0)
    cases = [{"x": torch.randn(300, 7), "y": torch.randn(300, 3), "name": str(i)} for i in range(5)]
    stats = fit_stats(cases)
    return model_class(hidden=16), fixed_graphs(cases, stats, n_points=200, k=8), stats


def test_splits_do_not_overlap(tmp_path):
    names = [f"case{i}" for i in range(50)]
    for n in names:
        (tmp_path / n).mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps({"full_train": names[:40], "full_test": names[40:]}))
    parts = {p: set(case_names(tmp_path, "full", p)) for p in ("train", "val", "test")}
    assert [len(parts[p]) for p in ("train", "val", "test")] == [32, 8, 10]
    assert not parts["train"] & parts["val"] and not (parts["train"] | parts["val"]) & parts["test"]


def test_nearest_neighbours():
    pos = torch.tensor([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
    assert nearest_neighbours(pos, k=2).tolist() == [[0, 1], [1, 0], [2, 1]]


@pytest.mark.parametrize("model_class", [RegDGCNN, MLP])
def test_gradients_match_finite_differences(model_class):
    model, graphs, stats = small_setup(model_class)
    model.double()
    g = {k: v.double() if v.is_floating_point() else v for k, v in graphs[0].items()}
    stats = {k: v.double() for k, v in stats.items()}
    _, fields, grad = predict_with_gradients(model, g, stats)
    h = 1e-6
    for axis in (0, 1):
        step = torch.zeros_like(g["x"])
        step[:, axis] = h
        step[:, 4] = h * g["sdf_grad"][:, axis]
        step = step / stats["x_std"]
        ahead, behind = (model(g["x"] + s * step, g["neighbours"]) for s in (1, -1))
        expected = (ahead - behind) / (2 * h) * stats["y_std"]
        assert torch.allclose(grad[axis], expected, atol=1e-7)


def test_euler_residuals_vanish_for_stagnation_flow():
    # u = x, v = -y, p = -(x^2 + y^2) / 2 satisfies steady Euler exactly
    x, y = torch.rand(2, 50, dtype=torch.float64)
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    fields = torch.stack([x, -y, -(x**2 + y**2) / 2], 1)
    grad = torch.stack([torch.stack([one, zero, -x], 1), torch.stack([zero, -one, -y], 1)])
    assert euler_residuals(fields, grad, 1.0, x > -1).max() < 1e-20


def test_physics_loss_reaches_the_weights():
    model, graphs, stats = small_setup()
    _, residuals = physics_loss(model, graphs[0], stats)
    residuals.sum().backward()
    assert model.ec1.mlp[0].weight.grad.abs().sum() > 0


def test_each_simulation_is_scored_the_same_in_train_and_eval_mode():
    model, graphs, _ = small_setup()
    a = model.train()(graphs[0]["x"], graphs[0]["neighbours"])
    b = model.eval()(graphs[0]["x"], graphs[0]["neighbours"])
    assert torch.equal(a, b)


def test_new_airfoil_nodes(tmp_path):
    """A .dat file is scaled to chord 1, and nodes lie on or outside the airfoil."""
    from src.predict import load_airfoil, mesh_nodes, wall_distance

    x = (1 + np.cos(np.linspace(0, 2 * np.pi, 121))) / 2
    y = 0.2 * np.sqrt(x) * (1 - x) * np.where(np.arange(121) <= 60, 1, -1)
    np.savetxt(tmp_path / "foil.dat", np.column_stack([x, y]) * 100 + 300, header="test foil", comments="")
    outline = load_airfoil(str(tmp_path / "foil.dat"))
    assert np.allclose([outline[:, 0].min(), outline[:, 0].max()], [0, 1], atol=1e-3)
    nodes, n_wall = mesh_nodes(outline, aoa=5)
    distance = wall_distance(nodes, outline)
    assert distance[:n_wall].max() < 1e-5 and distance[n_wall:].min() > 0
    assert 100_000 < len(nodes) < 250_000
