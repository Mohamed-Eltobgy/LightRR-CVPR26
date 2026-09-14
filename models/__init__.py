import importlib

import models.losses as losses
from models.arch import *


def make_model(name: str):
    """Build the LightRR training wrapper selected by --model."""
    base = importlib.import_module('models.' + name)
    return getattr(base, 'LightRRDistill')
