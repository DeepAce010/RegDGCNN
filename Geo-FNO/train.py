"""Train the Geo-FNO with the same data, inputs, loss and node budget as the PINN.

    PYTHONPATH=. python Geo-FNO/train.py --data data/flow_cases --out checkpoints/geofno
"""
import argparse

import torch
from model import GeoFNO

from src.flow_data import add_arguments, train

p = argparse.ArgumentParser()
add_arguments(p)
args = p.parse_args()
torch.manual_seed(args.seed)
train(GeoFNO(), args)
