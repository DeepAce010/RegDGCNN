# Geo-FNO

A Fourier neural operator on the AirfRANS C-grid, built to compare with the PINN in `src/pinn.py`.

- **Grid:** the mesh around the airfoil unrolls into a 128 x 64 rectangle (8,192 nodes). Every grid point is a real mesh node, so training uses the CFD values directly.
- **Input and output:** the same as the PINN. Both get the potential flow of a panel method and predict the correction to it.
- **Training:** same airfoils, loss and optimiser as the PINN. The PINN also has the flow equations in its loss.
- **Scoring:** on every node of the full mesh. The correction is interpolated from the rectangle.

```bash
python -m src.prepare --data-root data/Dataset --out data/flow_cases
PYTHONPATH=. python Geo-FNO/train.py --data data/flow_cases --out checkpoints/geofno
python -m src.pinn --data data/flow_cases --out checkpoints/pinn
```

## Validation results

Trained on the full task (719 airfoils, 300 epochs). Errors on 80 held-out validation airfoils, in percent. The unseen test airfoils are not scored yet.

| Run | Seeds | x velocity | y velocity | Pressure | Surface pressure | Pressure lift |
|---|---|---|---|---|---|---|
| No physics loss | 3 | 0.84 | 1.50 | 1.63 | 2.26 | 0.20 |
| Physics loss | 3 | 0.90 | 1.51 | 1.63 | 2.23 | 0.23 |
| No physics loss, no potential flow | 1 | 0.98 | 1.47 | 1.27 | 1.03 | 0.51 |

Part of the pressure error comes from interpolating the 128 x 64 grid to the full mesh.
