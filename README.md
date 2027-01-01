# Predicting flow around unseen airfoils

A graph neural network that predicts velocity and pressure around a 2D airfoil from its shape and the inlet flow. The aim is to handle airfoils and flow conditions that were not in the training data, and to test whether adding the flow equations to the loss helps.

![Predicted flow around a NACA 2412 airfoil](results/figures/example_prediction.png)

*Predicted flow around a NACA 2412 at 60 m/s and 5 degrees. There is no CFD in this picture. The jagged surface pressure comes from grouping random mesh nodes.*

## Status

| Stage | State |
|---|---|
| 1. Supervised training | Trained on the `full` task, one seed. Results below. |
| 2. Physics loss | Trained with a control, one seed. Results below. |
| 3. PINN and Geo-FNO comparison | In progress. Validation results are in [Geo-FNO](Geo-FNO/README.md). |

Stage 3 starts both networks from a panel method solution, so they only learn the correction to it. Each one trains with and without the flow equations in the loss. The PINN is in `src/pinn.py` and the Fourier neural operator is in [Geo-FNO](Geo-FNO/README.md).

## Stage 1 results

![Stage 1 results](results/figures/stage1_results.png)

*Left: pressure R² on validation cases during training. Right: pressure error of both networks on each test case.*

199 test cases from the [AirfRANS](https://airfrans.readthedocs.io/en/latest/notes/dataset.html) `full` task, seed 0, 100 epochs. The checkpoint was picked on 80 held-out training cases. Scores use 8,000 random mesh nodes per case, not the full mesh.

| | Graph network | MLP baseline |
|---|---|---|
| R² x velocity | 0.984 | 0.924 |
| R² y velocity | 0.967 | 0.886 |
| R² pressure | 0.904 | 0.790 |
| Mean relative L2 error, pressure | 0.260 | 0.359 |
| Mean squared continuity residual | 7.31 | 1.46 |

The graph network scores higher on every field. On single cases its pressure error is lower in 143 of 199. Its velocity gradients satisfy continuity less well than the MLP's. Stage 2 tests whether the physics loss fixes that (next section). The `full` task draws test cases from the same range of conditions as training, so it does not test flow conditions outside that range.

Scores for every case are in `results/stage1/`.

## Stage 2 results

![Stage 2 results](results/figures/stage2_results.png)

*Each point is one test case. Black bars are medians.*

Two runs start from the Stage 1 network. One adds the physics loss (weight 0.001). The control trains the same way without it. Same 199 test cases, seed 0.

| | Stage 1 | Stage 2, no physics | Stage 2, physics |
|---|---|---|---|
| R² x velocity | 0.984 | 0.986 | 0.983 |
| R² y velocity | 0.967 | 0.969 | 0.968 |
| R² pressure | 0.904 | 0.911 | 0.908 |
| Mean relative L2 error, pressure | 0.260 | 0.249 | 0.261 |
| Continuity residual | 7.31 | 7.45 | 1.04 |
| x momentum residual | 2.30 | 2.33 | 0.57 |
| y momentum residual | 5.28 | 5.29 | 0.89 |

The physics loss lowers the mean of each residual by a factor of 4 to 7. All three fall on every test case, by 1.3 to 14 times. It does not improve accuracy. Compared with the control, mean errors are 4 to 9 percent higher. The small gain in pressure R² over Stage 1 also appears without physics, so the physics loss does not explain it.

Low residuals alone do not mean a better prediction: the MLP also has low residuals and the largest errors. The residuals of the CFD fields themselves have not been measured yet.

Training was set to 30 epochs and stopped at a 10 hour limit, after 27 epochs with physics and 28 without. The best validation epoch was 14 for both. The physics weight was set after looking at Stage 1 residuals on the test cases, so it should be confirmed on validation cases.

Scores for every case are in `results/stage2/`.

## Method

- **Input per node:** position, inlet velocity, distance to the airfoil
- **Output per node:** x velocity, y velocity, pressure
- **Graph:** 8,000 nodes per case, redrawn every epoch, 16 nearest neighbours
- **Network:** four EdgeConv blocks (width 256), one skip connection, MLP decoder
- **Normalisation:** LayerNorm, because each step sees one simulation and BatchNorm would remove the constant inlet velocity
- **Baseline:** an MLP of the same width that sees no neighbours
- **Stage 2 loss:** data error plus steady Euler residuals, taken more than 0.02 m from the wall
- **Control:** the same Stage 2 training without the physics term

Spatial derivatives are carried forward through the network and recomputed in the backward pass. Stage 2 used 4.9 GB on a Kaggle T4 and about 21 minutes per epoch.

## Trained models

Three trained graph networks are in `checkpoints/`, about 3 MB each: `stage1/best.pt`, `stage2/best_control.pt` (no physics loss) and `stage2/best_physics.pt`.

## Run it

On Kaggle, import `notebooks/kaggle_stage1.ipynb`, then `notebooks/kaggle_stage2.ipynb`. On your own machine:

```bash
pip install -r requirements.txt
python -m pytest tests

python -m src.train_stage1 --data-root data/Dataset --task full
python -m src.train_stage2 --data-root data/Dataset
python -m src.evaluate --data-root data/Dataset --checkpoint checkpoints/stage2/best.pt --out results/stage2
```

To test models in the browser, start the app:

```bash
streamlit run app.py
```

It finds every model in `checkpoints/`. Test them on AirfRANS airfoils they never saw, with the CFD answer beside the prediction, or on your own `.dat` file. The unseen airfoils must be in `data/test_cases` ([data/README.md](data/README.md)).

To predict a new airfoil from the command line, give its shape, the airspeed and the angle of attack:

```bash
python -m src.predict --airfoil my_airfoil.dat --speed 60 --aoa 5 --checkpoint checkpoints/stage2/best_control.pt --out predictions/my_airfoil
```

`--airfoil` takes a Selig `.dat` file or four NACA digits. Speed is in m/s for a 1 m chord. The training range is 31 to 94 m/s and -5 to 15 degrees. There is no CFD mesh for a new shape, so nodes are placed as in the AirfRANS mesh generator.

Tasks are `full`, `scarce`, `reynolds` and `aoa`. See [data/README.md](data/README.md).

## Next steps

1. Residuals of the CFD fields, and scores on the full mesh.
2. The `reynolds` and `aoa` tasks, which test unseen flow conditions.
3. Three seeds for every reported number.
4. Lift and drag errors.

**Known limit:** the Euler residuals ignore viscosity and turbulence, so they do not constrain the boundary layer, and they are only approximate in the wake.

## Licence

MIT, see [LICENSE](LICENSE). AirfRANS has its own licence.

## Author

Dipesh Paudel, B.E. Aerospace Engineering, IOE Pulchowk Campus, Nepal
