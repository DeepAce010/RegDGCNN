"""Save the unseen test cases in the compact form that app.py reads.

    python -m src.export_cases --data-root data/Dataset --out data/test_cases
"""
import argparse
import os
import shutil

import airfrans as af
import numpy as np

from src.data import case_names

p = argparse.ArgumentParser()
p.add_argument("--data-root", required=True)
p.add_argument("--out", default="data/test_cases")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
shutil.copy(os.path.join(args.data_root, "manifest.json"), args.out)
for name in case_names(args.data_root, "full", "test"):
    sim = af.Simulation(root=args.data_root, name=name)
    x = np.concatenate([sim.position, sim.input_velocity, sim.sdf], axis=1)
    y = np.concatenate([sim.velocity, sim.pressure], axis=1)
    np.savez_compressed(os.path.join(args.out, name + ".npz"), x=x.astype(np.float32),
                        y=y.astype(np.float32), wall=sim.surface)
