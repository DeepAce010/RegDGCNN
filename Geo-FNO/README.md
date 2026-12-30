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

Not trained on the full dataset yet.
