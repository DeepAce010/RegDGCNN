# Data

This project uses [AirfRANS](https://airfrans.readthedocs.io/en/latest/notes/dataset.html): 1,000 RANS simulations of flow over NACA 4 and 5 digit airfoils. The dataset is not stored here.

Download the cropped, pre-processed simulations with the `airfrans` package:

```python
import airfrans as af
af.dataset.download(root="data", file_name="Dataset", unzip=True, OpenFOAM=False)
```

Pass the folder that contains `manifest.json` as `--data-root`.

The official splits in `manifest.json` are used as they are. 80 training cases are held out for validation. Test cases are only read by `src/evaluate.py`.

| Task | What is unseen at test time |
|---|---|
| `full` | airfoil shapes |
| `scarce` | airfoil shapes, with fewer training cases |
| `reynolds` | airfoil shapes and Reynolds number range |
| `aoa` | airfoil shapes and angle of attack range |

For the app, save the test cases in compact form (about 800 MB):

```bash
python -m src.export_cases --data-root data/Dataset --out data/test_cases
```
