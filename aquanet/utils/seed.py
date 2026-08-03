"""Seeding. Determinism is enabled at some throughput cost; the study needs comparability
across seeds more than it needs speed."""
import os
import random

import numpy as np
import torch


def set_seed(seed=42, verbose=True):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if verbose:
        print(f'[seed] {seed}')
